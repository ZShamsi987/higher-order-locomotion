# Betti numbers, harmonic edge bases, and alignment of the trot/pace generator
# flows with the harmonic subspace, used for topology checks and gait readout.
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from holo.morphology.cell_complex import (
    FULL_FOOT_EDGES,
    PACE_CYCLE,
    TROT_CYCLE,
    CellComplex,
    OrientedEdge,
)
from holo.morphology.hodge_ops import hodge_laplacians


@dataclass(frozen=True)
class BettiNumbers:
    beta0: int
    beta1: int
    beta2: int


@dataclass(frozen=True)
class GeneratorAlignment:
    names: tuple[str, ...]
    projected_generators: np.ndarray
    gram: np.ndarray
    rank: int


def matrix_rank(matrix: np.ndarray, *, rtol: float = 1e-10) -> int:
    """Numerical rank that handles empty matrices consistently."""
    if matrix.size == 0:
        return 0
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    tolerance = singular_values.max(initial=0.0) * max(matrix.shape) * rtol
    return int(np.sum(singular_values > tolerance))


def null_space(matrix: np.ndarray, *, rtol: float = 1e-10) -> np.ndarray:
    """Return an orthonormal basis for ker(matrix) as columns."""
    if matrix.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if matrix.shape[1] == 0:
        return np.zeros((0, 0), dtype=float)

    _u, singular_values, vh = np.linalg.svd(matrix, full_matrices=True)
    if singular_values.size == 0:
        rank = 0
    else:
        tolerance = singular_values.max(initial=0.0) * max(matrix.shape) * rtol
        rank = int(np.sum(singular_values > tolerance))
    return vh[rank:].T.copy()


def betti_numbers(complex_: CellComplex, *, rtol: float = 1e-10) -> BettiNumbers:
    """Compute Betti numbers for the finite 2D cell complex."""
    b1 = complex_.incidence_b1()
    b2 = complex_.incidence_b2()
    rank_b1 = matrix_rank(b1, rtol=rtol)
    rank_b2 = matrix_rank(b2, rtol=rtol)
    return BettiNumbers(
        beta0=len(complex_.nodes) - rank_b1,
        beta1=len(complex_.edges) - rank_b1 - rank_b2,
        beta2=len(complex_.faces) - rank_b2,
    )


def harmonic_basis(complex_: CellComplex, *, rtol: float = 1e-10) -> np.ndarray:
    """Return an orthonormal edge-space basis for ker(L1)."""
    b1 = complex_.incidence_b1()
    b2 = complex_.incidence_b2()
    laplacians = hodge_laplacians(b1, b2)
    return null_space(laplacians.l1, rtol=rtol)


def harmonic_projector(
    complex_: CellComplex,
    *,
    rtol: float = 1e-10,
) -> np.ndarray:
    """Return the orthogonal projector onto the harmonic edge subspace."""
    basis = harmonic_basis(complex_, rtol=rtol)
    return basis @ basis.T


def project_to_harmonic(
    complex_: CellComplex,
    edge_signal: np.ndarray,
    *,
    rtol: float = 1e-10,
) -> np.ndarray:
    """Project one edge signal onto the harmonic subspace."""
    values = np.asarray(edge_signal, dtype=float)
    if values.shape != (len(complex_.edges),):
        raise ValueError(
            f"expected edge signal shape {(len(complex_.edges),)}, "
            f"received {values.shape}"
        )
    return harmonic_projector(complex_, rtol=rtol) @ values


def edge_flow_from_cycle(
    edges: Sequence[OrientedEdge],
    cycle: Sequence[str],
) -> np.ndarray:
    """Return the signed edge-flow vector induced by an oriented cycle."""
    edge_index = {edge: index for index, edge in enumerate(edges)}
    values = np.zeros(len(edges), dtype=float)
    for source, target in zip(cycle, (*cycle[1:], cycle[0])):
        if (source, target) in edge_index:
            values[edge_index[(source, target)]] += 1.0
        elif (target, source) in edge_index:
            values[edge_index[(target, source)]] -= 1.0
        else:
            raise ValueError(
                f"cycle edge {(source, target)!r} is not in the edge set"
            )
    return values


def default_gait_generator_flows(
    edges: Sequence[OrientedEdge] = FULL_FOOT_EDGES,
) -> dict[str, np.ndarray]:
    """Return the default trot and pace generator flow targets."""
    return {
        "trot": edge_flow_from_cycle(edges, TROT_CYCLE),
        "pace": edge_flow_from_cycle(edges, PACE_CYCLE),
    }


def align_generators_to_harmonic(
    complex_: CellComplex,
    generator_flows: Mapping[str, np.ndarray] | None = None,
    *,
    rtol: float = 1e-10,
) -> GeneratorAlignment:
    """Project named generator targets into the current harmonic subspace."""
    flows = generator_flows or default_gait_generator_flows(complex_.edges)
    names = tuple(flows)
    generator_matrix = np.column_stack([np.asarray(flows[name], float) for name in names])
    if generator_matrix.shape[0] != len(complex_.edges):
        raise ValueError("generator edge dimension does not match complex")

    projector = harmonic_projector(complex_, rtol=rtol)
    projected = projector @ generator_matrix
    gram = projected.T @ projected
    return GeneratorAlignment(
        names=names,
        projected_generators=projected,
        gram=gram,
        rank=matrix_rank(projected, rtol=rtol),
    )


def harmonic_coordinates(
    complex_: CellComplex,
    edge_signal: np.ndarray,
    generator_flows: Mapping[str, np.ndarray] | None = None,
    *,
    observed_mask: np.ndarray | None = None,
    rtol: float = 1e-10,
) -> np.ndarray:
    """Read generator coordinates after contact-adaptive harmonic projection."""
    values = np.asarray(edge_signal, dtype=float)
    if values.shape != (len(complex_.edges),):
        raise ValueError(
            f"expected edge signal shape {(len(complex_.edges),)}, "
            f"received {values.shape}"
        )

    alignment = align_generators_to_harmonic(
        complex_,
        generator_flows,
        rtol=rtol,
    )
    if observed_mask is None:
        target = project_to_harmonic(complex_, values, rtol=rtol)
        design = alignment.projected_generators
    else:
        mask = np.asarray(observed_mask, dtype=bool)
        if mask.shape != values.shape:
            raise ValueError("observed_mask must match edge_signal shape")
        target = values[mask]
        design = alignment.projected_generators[mask]

    if matrix_rank(design, rtol=rtol) == 0:
        return np.zeros(len(alignment.names), dtype=float)
    coordinates, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coordinates
