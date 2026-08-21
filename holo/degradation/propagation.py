"""Multi-rank Hodge message passing over a joint-level cell complex.

Each layer updates nodes (rank 0), edges (rank 1) and optionally faces (rank 2).
The same-rank message is ``S_k = L_k H_k`` with the Hodge Laplacian
``L_k = B_k^T B_k + B_{k+1} B_{k+1}^T`` (so ``L_0 = B_1 B_1^T`` and
``L_2 = B_2^T B_2``). The cross-rank message ``C_k = B_k^T H_{k-1} + B_{k+1} H_{k+1}``
moves signal along the incidence operators; terms for ranks that do not exist are
omitted. The two are mixed as ``M_k = alpha_k S_k + (1 - alpha_k) C_k`` with
``alpha_k = sigmoid(logit_k)`` and applied as ``H_k <- H_k + RMSNorm(gate_k(M_k))``.
With ``normalize_laplacians=True`` each Laplacian is divided by its largest
eigenvalue so repeated application stays bounded across layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def _spectral_scale(operator: np.ndarray) -> float:
    """Return the largest eigenvalue magnitude of a symmetric operator.

    Used to normalise the Laplacians. Falls back to ``1.0`` for an all-zero
    operator (which cannot occur on a well-formed complex, but guards against a
    degenerate one supplied by a test).
    """
    if operator.size == 0 or not np.any(operator):
        return 1.0
    eigenvalues = np.linalg.eigvalsh(operator.astype(np.float64))
    largest = float(np.max(np.abs(eigenvalues)))
    return largest if largest > 0.0 else 1.0


@dataclass(frozen=True)
class HodgeOperators:
    """Pre-computed, buffer-ready operators for one fixed complex.

    Registered as buffers so they follow the module's device without being
    trainable; the topology is fixed by the robot.
    """

    boundary_1: torch.Tensor  # (nodes, edges)
    boundary_2: torch.Tensor  # (edges, faces)
    laplacian_0: torch.Tensor  # (nodes, nodes)
    laplacian_1: torch.Tensor  # (edges, edges)
    laplacian_2: torch.Tensor  # (faces, faces)

    @classmethod
    def from_incidence(
        cls,
        boundary_1: np.ndarray,
        boundary_2: np.ndarray,
        *,
        normalize_laplacians: bool = True,
    ) -> "HodgeOperators":
        """Assemble the three Hodge Laplacians from ``B1`` and ``B2``."""
        b1 = np.asarray(boundary_1, dtype=np.float32)
        b2 = np.asarray(boundary_2, dtype=np.float32)

        # Rank 0: only an upper term exists (no rank -1).
        laplacian_0 = b1 @ b1.T
        # Rank 1: both lower and upper terms exist.
        laplacian_1 = b1.T @ b1 + b2 @ b2.T
        # Rank 2: only a lower term exists (the complex has no rank 3).
        laplacian_2 = b2.T @ b2

        if normalize_laplacians:
            laplacian_0 = laplacian_0 / _spectral_scale(laplacian_0)
            laplacian_1 = laplacian_1 / _spectral_scale(laplacian_1)
            laplacian_2 = laplacian_2 / _spectral_scale(laplacian_2)

        # ``np.array(..., copy=True)`` rather than ``ascontiguousarray``: the
        # incidence arrays arrive read-only (they are shared across actors),
        # and torch refuses to wrap a non-writable buffer.
        def to_tensor(array: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.array(array, dtype=np.float32, copy=True))

        return cls(
            boundary_1=to_tensor(b1),
            boundary_2=to_tensor(b2),
            laplacian_0=to_tensor(laplacian_0),
            laplacian_1=to_tensor(laplacian_1),
            laplacian_2=to_tensor(laplacian_2),
        )


class RootMeanSquareNorm(nn.Module):
    """RMS layer normalisation with a learned per-channel gain.

    Unlike LayerNorm this does not subtract the mean. Oriented cochains carry
    signs (``+1`` and ``-1`` on an edge describe opposite flows), and
    mean-centring across channels would mix that structure.
    """

    def __init__(self, dimension: int, epsilon: float = 1e-8) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(dimension))
        self.epsilon = float(epsilon)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        mean_square = values.pow(2).mean(dim=-1, keepdim=True)
        return self.gain * values * torch.rsqrt(mean_square + self.epsilon)


class NormGate(nn.Module):
    """A learned gate whose opening depends on the magnitude of the message.

    The message is first mapped by a learned linear layer, then scaled by a
    sigmoid gate driven by the message's own root-mean-square magnitude::

        gate  = sigmoid(scale * rms(M) + bias)
        out   = gate * (W M)

    This lets a rank damp its own contribution when incoming messages are large
    and uninformative (for example around a joint whose actuator has failed)
    without an explicit attention mechanism.
    """

    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.projection = nn.Linear(dimension, dimension)
        # Initialised so the gate starts near fully open (sigmoid(2.0) ~ 0.88),
        # which keeps early training close to an ungated residual network.
        self.magnitude_scale = nn.Parameter(torch.zeros(1))
        self.magnitude_bias = nn.Parameter(torch.full((1,), 2.0))

    def forward(self, message: torch.Tensor) -> torch.Tensor:
        projected = self.projection(message)
        magnitude = message.pow(2).mean(dim=-1, keepdim=True).sqrt()
        gate = torch.sigmoid(self.magnitude_scale * magnitude + self.magnitude_bias)
        return gate * projected


class MultiRankHodgeLayer(nn.Module):
    """One residual propagation layer across ranks 0, 1, and optionally 2.

    Parameters
    ----------
    hidden_dimension:
        Width ``d`` shared by every rank, so incidence operators can move states
        between ranks without a projection.
    use_faces:
        When ``False`` the layer operates on nodes and edges only. This is the
        only difference between the node-edge and node-edge-face actors.
    """

    def __init__(
        self,
        hidden_dimension: int,
        *,
        use_faces: bool = True,
        live_ranks: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dimension = int(hidden_dimension)
        self.use_faces = bool(use_faces)

        available = (0, 1, 2) if use_faces else (0, 1)
        # ``live_ranks`` skips updates that nothing downstream reads. Only rank-0
        # states are decoded into actions, so the final layer's edge and face
        # updates and the penultimate layer's face update cannot affect the
        # output. Skipping them keeps weights that cannot learn out of the
        # parameter count used for capacity matching.
        # See MultiRankHodgeActor._live_rank_schedule.
        ranks = tuple(available) if live_ranks is None else tuple(
            rank for rank in available if rank in live_ranks
        )
        if 0 not in ranks:
            raise ValueError("rank 0 must always be live; it is the decoded rank")
        self.live_ranks = ranks

        # One gate, one norm, and one mixing coefficient per participating rank.
        # ParameterDict/ModuleDict keyed by rank keeps the parameter names
        # readable in checkpoints ("gate_1.projection.weight" rather than "3.0.w").
        self.gates = nn.ModuleDict(
            {str(rank): NormGate(self.hidden_dimension) for rank in ranks}
        )
        self.norms = nn.ModuleDict(
            {str(rank): RootMeanSquareNorm(self.hidden_dimension) for rank in ranks}
        )
        # alpha stored unconstrained; sigmoid maps it into (0, 1). Zero-init means
        # the layer starts with an even split between same-rank and cross-rank
        # messages instead of committing to either.
        self.mixing_logits = nn.ParameterDict(
            {str(rank): nn.Parameter(torch.zeros(1)) for rank in ranks}
        )

    def _mix_and_update(
        self, rank: int, state: torch.Tensor, same_rank: torch.Tensor, cross_rank: torch.Tensor
    ) -> torch.Tensor:
        """Combine the two message types and apply the gated residual update."""
        alpha = torch.sigmoid(self.mixing_logits[str(rank)])
        message = alpha * same_rank + (1.0 - alpha) * cross_rank
        gated = self.gates[str(rank)](message)
        return state + self.norms[str(rank)](gated)

    def forward(
        self,
        node_state: torch.Tensor,
        edge_state: torch.Tensor,
        face_state: torch.Tensor | None,
        operators: HodgeOperators,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Propagate one layer.

        Shapes are ``(batch, cells_of_rank, hidden_dimension)``. The operators act
        on the cell axis, so each is applied with ``einsum`` over that axis while
        the batch and feature axes ride along untouched.
        """
        if self.use_faces and face_state is None:
            raise ValueError("face state is required when use_faces is True")

        # --- rank 0 (nodes): always live, since actions are decoded from it ---
        same_rank_nodes = torch.einsum("ij,bjd->bid", operators.laplacian_0, node_state)
        # Nodes receive only from edges: C_0 = B_1 H_1.
        cross_rank_nodes = torch.einsum("ne,bed->bnd", operators.boundary_1, edge_state)
        updated_nodes = self._mix_and_update(0, node_state, same_rank_nodes, cross_rank_nodes)

        # --- rank 1 (edges) --------------------------------------------------
        if 1 in self.live_ranks:
            same_rank_edges = torch.einsum("ij,bjd->bid", operators.laplacian_1, edge_state)
            # Edges receive from nodes below: B_1^T H_0.
            cross_rank_edges = torch.einsum("en,bnd->bed", operators.boundary_1.T, node_state)
            if self.use_faces and face_state is not None:
                # ... and from faces above: + B_2 H_2.
                cross_rank_edges = cross_rank_edges + torch.einsum(
                    "ef,bfd->bed", operators.boundary_2, face_state
                )
            updated_edges = self._mix_and_update(
                1, edge_state, same_rank_edges, cross_rank_edges
            )
        else:
            # Rank not live: nothing downstream reads it, so pass it through.
            updated_edges = edge_state

        # --- rank 2 (faces) --------------------------------------------------
        if self.use_faces and 2 in self.live_ranks and face_state is not None:
            same_rank_faces = torch.einsum("ij,bjd->bid", operators.laplacian_2, face_state)
            # Faces receive only from edges: C_2 = B_2^T H_1.
            cross_rank_faces = torch.einsum("fe,bed->bfd", operators.boundary_2.T, edge_state)
            updated_faces = self._mix_and_update(
                2, face_state, same_rank_faces, cross_rank_faces
            )
        else:
            updated_faces = face_state

        return updated_nodes, updated_edges, updated_faces

    def mixing_coefficients(self) -> dict[int, float]:
        """Return the current ``alpha`` per rank, for diagnostics.

        After training these show whether the network uses cross-rank messages
        or has collapsed to same-rank propagation.
        """
        return {
            int(rank): float(torch.sigmoid(parameter).item())
            for rank, parameter in self.mixing_logits.items()
        }


__all__ = [
    "HodgeOperators",
    "MultiRankHodgeLayer",
    "NormGate",
    "RootMeanSquareNorm",
]
