#!/usr/bin/env python3
"""Two checks that run on a CPU in under a minute and need no model or dataset.

1. Build the adapter for a weight of the size of the GPT-2 output head and print its parameters.
2. Compare the plain chain with the interleaved qubit ordering: ranks of the mode unfoldings of the
   circuit-generated core factor, for random gate angles.
"""
from __future__ import annotations

import math

import torch

from twvqc import TWVQCAdapter, born_probabilities, chain_pairs, unfolding_singular_values


def adapter_summary() -> None:
    print("1. Adapter for a 50257 x 768 weight (GPT-2 output head)")
    adapter = TWVQCAdapter(50257, 768, (75, 80, 80, 81), ring_rank=4, core_dim=16, depth=2, ordering="interleaved", seed=1)
    counts = adapter.param_counts()
    for name, n in counts.items():
        print(f"     {name:28s} {n:>7,}")
    print(f"     {'total':28s} {sum(counts.values()):>7,}   (full weight: {50257 * 768:,})")
    core = adapter.core()
    dw = adapter.delta_weight()
    print(f"   circuit: {adapter.n_qubits} qubits, {adapter.depth} layers -> core factor {tuple(core.shape)} with {core.numel():,} entries")
    print(f"   weight update: shape {tuple(dw.shape)}, standard deviation {dw.std().item():.1e} at initialization")
    loss = dw.square().sum()
    loss.backward()
    print(f"   gradients reach the circuit angles: |grad theta| = {adapter.theta.grad.norm().item():.2e}, "
          f"|grad phi| = {adapter.phi.grad.norm().item():.2e}\n")


def rank_comparison(n_qubits: int = 16, n_modes: int = 4, draws: int = 20) -> None:
    print("2. Unfolding ranks of the 16 x 16 x 16 x 16 core factor from a 16-qubit circuit, random angles")
    print("   rank: numerical rank, first/last mode and inner modes.  r95: singular values needed for 95% of the energy.")
    print(f"   {'ordering':12s} {'D':>2s}  {'rank (outer / inner)':>21s}  {'mean r95':>8s}")
    side = 2 ** (n_qubits // n_modes)
    for ordering in ("chain", "interleaved"):
        pairs = chain_pairs(n_qubits, ordering, n_modes)
        for depth in (1, 2, 4):
            gen = torch.Generator().manual_seed(1000 * depth + 7)
            ranks, r95 = [], []
            for _ in range(draws):
                theta = torch.rand(depth * n_qubits, dtype=torch.float64, generator=gen) * 2 * math.pi
                phi = torch.rand(depth * (n_qubits - 1), dtype=torch.float64, generator=gen) * 2 * math.pi
                p = born_probabilities(theta, phi, n_qubits, depth, pairs)
                core = (p - p.mean()).reshape((side,) * n_modes)
                for mode in range(n_modes):
                    sv = unfolding_singular_values(core, mode)
                    ranks.append(int((sv > 1e-9 * sv[0]).sum()))
                    energy = torch.cumsum(sv ** 2, 0) / torch.sum(sv ** 2)
                    r95.append(int(torch.searchsorted(energy, torch.tensor(0.95, dtype=energy.dtype))) + 1)
            ranks_t = torch.tensor(ranks).reshape(draws, n_modes)
            outer, inner = ranks_t[:, [0, -1]], ranks_t[:, 1:-1]

            def span(x: torch.Tensor) -> str:
                lo, hi = int(x.min()), int(x.max())
                return f"{lo}" if lo == hi else f"{lo}-{hi}"

            print(f"   {ordering:12s} {depth:>2d}  {span(outer) + ' / ' + span(inner):>21s}  {sum(r95) / len(r95):>8.1f}")
    print("   Both orderings use the same gates and the same number of parameters.")
    print("   With the interleaved ordering one layer already gives full rank (16) in every mode.")


if __name__ == "__main__":
    torch.set_num_threads(4)
    adapter_summary()
    rank_comparison()
