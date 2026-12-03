# Quantum Parameter Generation for Language Model Adaptation via Tensor-Network Decoding

A minimal implementation of the method of the paper, with one experiment that reproduces a result of the paper on a single GPU in about 11 minutes.

## The method in short

The weight update `dW` of a pretrained layer is written as a Tensor Wheel (TW) decomposition: several ring factors joined in a ring, plus one core factor that connects them.

- A variational quantum circuit generates **only the core factor**. Its Born probabilities, centered and scaled, are the entries of the core factor.
- The **ring factors** are ordinary trainable parameters. They decode the core factor into the weight update, so no separate mapping network is needed.
- The qubits of different modes of the core factor are **interleaved** along the chain of entangling gates. Every two-qubit gate then joins two modes, and a shallow circuit already gives a core factor with high unfolding ranks.

The circuit is simulated exactly with PyTorch. No quantum hardware and no quantum software package is needed.

## Files

| File | Content |
|---|---|
| `twvqc/circuit.py` | State-vector simulation of the circuit: `R_X` rotations and a chain of controlled-`R_X` gates, Born probabilities, qubit orderings |
| `twvqc/tensor_wheel.py` | Tensor Wheel contraction |
| `twvqc/adapter.py` | `TWVQCAdapter`: ring factors, circuit-generated core factor, initialization |
| `quickstart.py` | Two checks on a CPU, about 10 seconds, no downloads |
| `train_gpt2.py` | Fine-tuning of the GPT-2 output head on WikiText-2 |

## Installation

```bash
git clone https://github.com/justicbro/VQC-TN.git
cd VQC-TN
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.9.1, Transformers 4.57.5 and Datasets 5.0.0, and with Python 3.8, PyTorch 2.4.1, Transformers 4.46.3 and Datasets 3.1.0.

## Quick check

```bash
python quickstart.py
```

The first part builds the adapter for a weight of the size of the GPT-2 output head and prints its parameters:

```
ring factors                  80,896
R_X angles                        32
CR_X angles                       30
core scale s                       1
update scale alpha (fixed)         1
total                         80,960   (full weight: 38,597,376)
```

The second part compares the plain chain with the interleaved ordering. It draws random gate angles and prints the ranks of the mode unfoldings of the core factor. These are the values of the rank table in the paper:

```
ordering      D   rank (outer / inner)  mean r95
chain         1                  3 / 5       1.5
chain         2                 6 / 16       2.0
chain         4                16 / 16       3.5
interleaved   1                16 / 16       3.6
interleaved   2                16 / 16       5.3
interleaved   4                16 / 16       7.5
```

Both orderings use the same gates and the same number of parameters. With the interleaved ordering, one layer already gives full rank in every mode.

## GPT-2 on WikiText-2

```bash
python train_gpt2.py --seed 1
```

GPT-2 stays frozen. The adapter is added to its 50257 x 768 output head and is trained for three epochs. The run downloads GPT-2 and WikiText-2 from the Hugging Face Hub. It takes about 11 minutes and less than 4 GB of memory on one NVIDIA RTX A5000.

| Seed | Validation perplexity | Test perplexity |
|---|---|---|
| 1 | 27.728 | 30.224 |
| 42 | 27.703 | 30.251 |
| 2026 | 27.676 | 30.267 |
| Mean ± std | 27.70 ± 0.03 | 30.25 ± 0.02 |

The mean and the standard deviation are the values reported in the paper. GPT-2 without fine-tuning has a validation perplexity of 41.97 in this setting. The numbers above come from this code on the hardware and the first software versions listed above. Other hardware or versions can change the last digits.

Setting, as in the paper:

- Ring rank `R = 4`, core factor of size `16 x 16 x 16 x 16`, 16 qubits, `D = 2` layers, interleaved ordering.
- Sequence length 256, batch size 4, AdamW, learning rate `1e-3` for the ring factors and the gate angles and `0.1` for the core scale. The update scale `alpha` keeps its initial value.
- The validation perplexity is measured every 200 steps on the first 50 batches of the validation split. The test perplexity is measured on the full test split, with the checkpoint of the best validation perplexity.
- The frozen GPT-2 runs in training mode during fine-tuning, so its dropout is active.

Other options:

```bash
python train_gpt2.py --ordering chain          # the same circuit without the interleaved ordering
python train_gpt2.py --depth 8                 # a deeper circuit
python train_gpt2.py --seed 1 --max-steps 400  # short test run, about one minute
python train_gpt2.py --seed 1 --out results/seed1.json
```

## Using the adapter on another layer

```python
import torch
from twvqc import TWVQCAdapter

# a 768 x 768 weight, reshaped into a fourth-order tensor of size 24 x 32 x 24 x 32
adapter = TWVQCAdapter(768, 768, (24, 32, 24, 32), ring_rank=4, core_dim=16, depth=2)

x = torch.randn(8, 768)
y = frozen_linear(x) + adapter(x)      # adapter(x) = x @ dW^T
dW = adapter.delta_weight()            # merge it into the frozen weight after training
```

`mode_dims` gives the sizes of the tensor that the weight update is reshaped into. Their product must equal `in_features` times a number that is at least `out_features`. With `N` modes of the core factor and core size `L`, the circuit has `ceil(log2(L^N))` qubits.

## Scope

This repository covers the proposed method on the GPT-2 output head. The baselines and the other experiments of the paper are not included.

## Citation

The paper is under review. A citation will be added here.

## License

This code is released under the MIT License. See `LICENSE`.
