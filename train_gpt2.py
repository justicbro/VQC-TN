#!/usr/bin/env python3
"""Fine-tune the language-model head of GPT-2 on WikiText-2 with the circuit-generated Tensor Wheel adapter.

GPT-2 stays frozen. The adapter adds a weight update dW to the 50257 x 768 head. With the default
settings it has 80,960 parameters, of which 62 are circuit angles.

    python train_gpt2.py --seed 1                 # 3 epochs, about 11 minutes on one GPU
    python train_gpt2.py --seed 1 --max-steps 200 # short test run
    python train_gpt2.py --ordering chain         # the same circuit without the interleaved qubit ordering
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from twvqc import TWVQCAdapter

# The update of the 50257 x 768 head is built for 225^2 = 50625 rows and reshaped into a
# fourth-order tensor: 75 * 80 * 80 * 81 = 50625 * 768. The 368 extra rows are cut off.
GPT2_MODE_DIMS = (75, 80, 80, 81)


class Blocks(Dataset):
    """Consecutive blocks of `block_size` tokens."""

    def __init__(self, tokens: torch.Tensor, block_size: int) -> None:
        n = (tokens.numel() // block_size) * block_size
        self.data = tokens[:n].view(-1, block_size)

    def __len__(self) -> int:
        return self.data.size(0)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx].clone()


def load_tokens(tokenizer, split: str) -> torch.Tensor:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(t for t in ds["text"] if t and t.strip())
    # the whole split is tokenized at once and cut into blocks afterwards, so the length warning does not apply
    return tokenizer(text, return_tensors="pt", add_special_tokens=False, verbose=False)["input_ids"].reshape(-1)


class HeadAdaptedLM(nn.Module):
    """Frozen causal language model with an additive adapter on its output head."""

    def __init__(self, base: nn.Module, adapter: nn.Module) -> None:
        super().__init__()
        self.base, self.adapter = base, adapter
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Mean next-token cross-entropy of a batch of blocks."""
        hidden = self.base.transformer(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).last_hidden_state
        logits = self.base.lm_head(hidden) + self.adapter(hidden)
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1))


@torch.no_grad()
def evaluate(model: HeadAdaptedLM, loader: DataLoader, device: torch.device, max_batches: int | None = None) -> dict:
    model.eval()
    total, n_tokens = 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = batch.to(device)
        n = batch[:, 1:].numel()
        total += float(model(batch).item()) * n
        n_tokens += n
    nll = total / max(n_tokens, 1)
    return {"nll": nll, "ppl": math.exp(nll), "tokens": n_tokens}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--ordering", choices=["interleaved", "chain"], default="interleaved")
    p.add_argument("--depth", type=int, default=2, help="number of circuit layers D")
    p.add_argument("--ring-rank", type=int, default=4, help="ring rank R")
    p.add_argument("--core-dim", type=int, default=16, help="size L of every mode of the core factor")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max-steps", type=int, default=None, help="stop after this many steps (overrides --epochs)")
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate of the ring factors and the circuit angles")
    p.add_argument("--lr-core-scale", type=float, default=0.1, help="learning rate of the core scale s")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=50, help="validation batches used during training")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=None, help="write the results to this JSON file")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    base = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()
    adapter = TWVQCAdapter(
        base.config.vocab_size, base.config.n_embd, GPT2_MODE_DIMS,
        ring_rank=args.ring_rank, core_dim=args.core_dim, depth=args.depth, ordering=args.ordering,
        seed=args.seed, device=device,
    )
    model = HeadAdaptedLM(base, adapter).to(device)
    counts = adapter.param_counts()
    print(f"[adapter] {adapter.n_qubits} qubits, depth {adapter.depth}, {args.ordering} ordering", flush=True)
    print(f"[adapter] parameters: {counts} -> total {sum(counts.values()):,}", flush=True)

    train_set = Blocks(load_tokens(tokenizer, "train"), args.block_size)
    valid_set = Blocks(load_tokens(tokenizer, "validation"), args.block_size)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size, shuffle=False)
    max_steps = args.max_steps if args.max_steps is not None else int(round(args.epochs * len(train_loader)))
    print(f"[data] {len(train_loader)} steps per epoch, training for {max_steps} steps", flush=True)

    # alpha keeps its initial value (learning rate 0). It still counts in the gradient-norm clipping below.
    optimizer = torch.optim.AdamW([
        {"params": [*adapter.rings, adapter.theta, adapter.phi], "lr": args.lr},
        {"params": [adapter.core_scale], "lr": args.lr_core_scale},
        {"params": [adapter.alpha], "lr": 0.0},
    ])

    metrics = evaluate(model, valid_loader, device, args.eval_batches)
    print(f"[eval] step 0: validation perplexity {metrics['ppl']:.3f} (GPT-2 without fine-tuning)", flush=True)
    history = [{"step": 0, **metrics}]
    best = {"step": 0, **metrics}
    best_state = {k: v.detach().clone() for k, v in adapter.state_dict().items()}

    # model.train() also puts the frozen GPT-2 in training mode, so its dropout (p = 0.1) is active
    # during fine-tuning. The paper's runs do the same.
    model.train()
    step, t0 = 0, time.perf_counter()
    while step < max_steps:
        for batch in train_loader:
            if step >= max_steps:
                break
            loss = model(batch.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % args.eval_every == 0 or step == max_steps:
                metrics = evaluate(model, valid_loader, device, args.eval_batches)
                history.append({"step": step, **metrics})
                print(f"[eval] step {step}: validation perplexity {metrics['ppl']:.3f}", flush=True)
                if metrics["ppl"] < best["ppl"]:
                    best = {"step": step, **metrics}
                    best_state = {k: v.detach().clone() for k, v in adapter.state_dict().items()}
                model.train()
    wall = time.perf_counter() - t0

    # test perplexity of the checkpoint with the best validation perplexity, on the full test split
    adapter.load_state_dict(best_state)
    test_loader = DataLoader(Blocks(load_tokens(tokenizer, "test"), args.block_size), batch_size=args.batch_size)
    test = evaluate(model, test_loader, device)
    print(f"[done] best validation perplexity {best['ppl']:.3f} at step {best['step']} | "
          f"test perplexity {test['ppl']:.3f} | training time {wall:.0f} s", flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "n_qubits": adapter.n_qubits, "param_counts": counts, "n_params": sum(counts.values()),
            "max_steps": max_steps, "train_seconds": wall, "best_validation": best, "test": test, "history": history,
        }, indent=2))
        print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
