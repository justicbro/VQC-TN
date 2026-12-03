"""Tensor Wheel (TW) decomposition: N ring factors joined in a ring, plus one core factor.

    X[i_1, ..., i_N] = sum over r, l of
        G_1[r_1, i_1, l_1, r_2] * G_2[r_2, i_2, l_2, r_3] * ... * G_N[r_N, i_N, l_N, r_1] * C[l_1, ..., l_N]

Ring factor k has shape (R, I_k, L, R). The core factor C has shape (L, ..., L).
Without the core factor (L = 1) this is a tensor ring.
"""
from __future__ import annotations

import string

import torch


def ring_factor_shapes(mode_dims: tuple[int, ...], ring_rank: int, core_dim: int) -> list[tuple[int, int, int, int]]:
    """Shapes (R, I_k, L, R) of the N ring factors."""
    return [(ring_rank, int(i), core_dim, ring_rank) for i in mode_dims]


def tw_reconstruct(rings: list[torch.Tensor], core: torch.Tensor) -> torch.Tensor:
    """Contract the ring factors with the core factor into the full tensor of shape (I_1, ..., I_N).

    The factors are contracted one after another, so the largest intermediate tensor
    stays far smaller than the (prod L) x (prod I) matrix of a direct contraction.
    """
    n = len(rings)
    if n < 3 or n > 8:
        raise ValueError(f"need between 3 and 8 ring factors, got {n}")
    if tuple(core.shape) != tuple(int(g.shape[2]) for g in rings):
        raise ValueError(f"core shape {tuple(core.shape)} does not match the ring factors")

    r = string.ascii_uppercase[:n]             # ring indices
    i = string.ascii_lowercase[:n]             # physical indices
    l = string.ascii_uppercase[n:2 * n]        # core indices

    # first ring factor with the core factor
    t = torch.einsum(f"{r[0]}{i[0]}{l[0]}{r[1]},{''.join(l)}->{r[0]}{i[0]}{r[1]}{''.join(l[1:])}", rings[0], core)
    # middle ring factors
    for k in range(1, n - 1):
        left, rest = "".join(i[:k]), "".join(l[k + 1:])
        t = torch.einsum(
            f"{r[0]}{left}{r[k]}{l[k]}{rest},{r[k]}{i[k]}{l[k]}{r[k + 1]}->{r[0]}{left}{i[k]}{r[k + 1]}{rest}",
            t, rings[k],
        )
    # last ring factor closes the ring
    left = "".join(i[:n - 1])
    return torch.einsum(
        f"{r[0]}{left}{r[n - 1]}{l[n - 1]},{r[n - 1]}{i[n - 1]}{l[n - 1]}{r[0]}->{left}{i[n - 1]}",
        t, rings[n - 1],
    )


def unfolding_singular_values(core: torch.Tensor, mode: int) -> torch.Tensor:
    """Singular values of the mode-`mode` unfolding of a tensor."""
    return torch.linalg.svdvals(core.movedim(mode, 0).reshape(core.shape[mode], -1))
