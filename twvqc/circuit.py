"""State-vector simulation of the variational quantum circuit.

Each of the D layers applies an R_X rotation to every qubit and then a chain of
controlled-R_X (CR_X) gates. The circuit is read out as the vector of its 2^Q Born
probabilities, which is differentiable with respect to all gate angles.

Qubit 0 is the most significant bit of the probability index. When the probability
vector is reshaped into a core factor with N modes, mode k is therefore indexed by
the k-th group of consecutive qubits.
"""
from __future__ import annotations

import torch


def interleaved_line(n_qubits: int, n_modes: int) -> tuple[int, ...]:
    """Order of the qubits along the CR_X chain for the interleaved assignment.

    The qubits are split into `n_modes` consecutive groups, one group per mode of the
    core factor, as evenly as possible. The line then visits the groups in turn, so
    two neighbours on the line always belong to different modes. For 16 qubits and
    4 modes the line is (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15).
    """
    base, extra = divmod(n_qubits, n_modes)
    sizes = [base + (k < extra) for k in range(n_modes)]
    starts = [sum(sizes[:k]) for k in range(n_modes)]
    return tuple(starts[k] + i for i in range(max(sizes)) for k in range(n_modes) if i < sizes[k])


def chain_pairs(n_qubits: int, ordering: str = "interleaved", n_modes: int = 4) -> tuple[tuple[int, int], ...]:
    """(control, target) pairs of the Q - 1 CR_X gates of one layer, in the order they are applied.

    "chain":       the gates join qubits (0, 1), (1, 2), ..., so most of them act inside one mode.
    "interleaved": the same chain along `interleaved_line`, so every gate joins two modes.
    Both orderings have the same number of gates and of parameters.
    """
    if ordering == "chain":
        line = tuple(range(n_qubits))
    elif ordering == "interleaved":
        line = interleaved_line(n_qubits, n_modes)
    else:
        raise ValueError(f"ordering must be 'chain' or 'interleaved', got {ordering!r}")
    return tuple((line[i], line[i + 1]) for i in range(n_qubits - 1))


def n_circuit_params(n_qubits: int, depth: int) -> tuple[int, int]:
    """Number of R_X angles and of CR_X angles of a circuit with `depth` layers."""
    return depth * n_qubits, depth * (n_qubits - 1)


def _rx_gate(angle: torch.Tensor, cdtype: torch.dtype) -> torch.Tensor:
    """angle [1] -> R_X gate [1, 2, 2]."""
    c = torch.cos(angle / 2.0)
    s = torch.sin(angle / 2.0)
    row0 = torch.stack([c, -1.0j * s], dim=1)
    row1 = torch.stack([-1.0j * s, c], dim=1)
    return torch.stack([row0, row1], dim=1).to(cdtype)


def _apply_1q(state: torch.Tensor, gate: torch.Tensor, qubit: int) -> torch.Tensor:
    """state [1, 2, ..., 2], gate [1, 2, 2]."""
    n = state.dim() - 1
    x = state.movedim(qubit + 1, 1).reshape(1, 2, -1)
    x = torch.bmm(gate, x)
    return x.reshape((1,) + (2,) * n).movedim(1, qubit + 1)


def _apply_crx(state: torch.Tensor, control: int, target: int, angle: torch.Tensor, cdtype: torch.dtype) -> torch.Tensor:
    """Controlled R_X: R_X(angle) on `target` where `control` is 1. state [1, 2, ..., 2], angle [1]."""
    n = state.dim() - 1
    x = state.movedim((control + 1, target + 1), (1, 2)).reshape(1, 2, 2, -1)
    c = torch.cos(angle / 2.0).to(cdtype).unsqueeze(-1)
    m = (-1.0j * torch.sin(angle / 2.0).to(cdtype)).unsqueeze(-1)
    row0, row1 = x[:, 0, 0], x[:, 0, 1]
    row2 = c * x[:, 1, 0] + m * x[:, 1, 1]
    row3 = m * x[:, 1, 0] + c * x[:, 1, 1]
    out = torch.stack([torch.stack([row0, row1], dim=1), torch.stack([row2, row3], dim=1)], dim=1)
    return out.reshape((1, 2, 2) + (2,) * (n - 2)).movedim((1, 2), (control + 1, target + 1))


def born_probabilities(
    theta: torch.Tensor,
    phi: torch.Tensor,
    n_qubits: int,
    depth: int,
    pairs: tuple[tuple[int, int], ...],
) -> torch.Tensor:
    """Born probabilities [2^Q] of the circuit applied to |0...0>.

    theta: [depth * Q] R_X angles, layer by layer.
    phi:   [depth * (Q - 1)] CR_X angles, layer by layer, in the order of `pairs`.
    The precision follows theta: float32 angles give a complex64 state, float64 a complex128 state.
    """
    cdtype = torch.complex128 if theta.dtype == torch.float64 else torch.complex64
    theta, phi = theta.unsqueeze(0), phi.unsqueeze(0)
    state = torch.zeros((1,) + (2,) * n_qubits, dtype=cdtype, device=theta.device)
    state[(slice(None),) + (0,) * n_qubits] = 1.0 + 0.0j
    i_theta = i_phi = 0
    for _ in range(depth):
        for q in range(n_qubits):
            state = _apply_1q(state, _rx_gate(theta[:, i_theta], cdtype), q)
            i_theta += 1
        for control, target in pairs:
            state = _apply_crx(state, control, target, phi[:, i_phi], cdtype)
            i_phi += 1
    return (torch.abs(state.reshape(-1)) ** 2).to(theta.dtype)
