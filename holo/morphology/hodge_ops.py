# Hodge Laplacians, boundary checks, and the Hodge decomposition, built from
# oriented incidence matrices and shared by message passing and the tests.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HodgeLaplacians:
    l0: np.ndarray
    l1_lower: np.ndarray
    l1_upper: np.ndarray
    l1: np.ndarray
    l2: np.ndarray


@dataclass(frozen=True)
class HodgeDecomposition:
    gradient: np.ndarray
    curl: np.ndarray
    harmonic: np.ndarray
    residual: np.ndarray


def hodge_laplacians(b1: np.ndarray, b2: np.ndarray) -> HodgeLaplacians:
    """Construct Hodge Laplacians from node-edge and edge-face incidence."""
    if b1.ndim != 2 or b2.ndim != 2:
        raise ValueError("b1 and b2 must both be matrices")
    if b1.shape[1] != b2.shape[0]:
        raise ValueError(
            "b1 edge dimension must match b2 edge dimension: "
            f"{b1.shape[1]} != {b2.shape[0]}"
        )

    l0 = b1 @ b1.T
    l1_lower = b1.T @ b1
    l1_upper = b2 @ b2.T
    l1 = l1_lower + l1_upper
    l2 = b2.T @ b2
    return HodgeLaplacians(
        l0=l0,
        l1_lower=l1_lower,
        l1_upper=l1_upper,
        l1=l1,
        l2=l2,
    )


def verify_boundary_of_boundary_is_zero(
    b1: np.ndarray,
    b2: np.ndarray,
    *,
    atol: float = 1e-8,
) -> bool:
    """Return whether B1 @ B2 vanishes for an oriented cell complex."""
    return bool(np.allclose(b1 @ b2, 0.0, atol=atol))


def project_onto_kernel(matrix: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Least-squares projection of values onto the null space of matrix."""
    _, singular_values, vh = np.linalg.svd(matrix)
    if singular_values.size == 0:
        return np.asarray(values, dtype=float)
    tolerance = singular_values.max(initial=0.0) * max(matrix.shape) * 1e-12
    rank = int(np.sum(singular_values > tolerance))
    basis = vh[rank:].T
    if basis.size == 0:
        return np.zeros_like(values, dtype=float)
    return basis @ (basis.T @ values)


def _orthonormal_column_basis(
    matrix: np.ndarray,
    *,
    rtol: float = 1e-10,
) -> np.ndarray:
    if matrix.size == 0 or matrix.shape[1] == 0:
        return np.zeros((matrix.shape[0], 0), dtype=float)
    u, singular_values, _vh = np.linalg.svd(matrix, full_matrices=False)
    tolerance = singular_values.max(initial=0.0) * max(matrix.shape) * rtol
    rank = int(np.sum(singular_values > tolerance))
    return u[:, :rank]


def project_onto_image(
    matrix: np.ndarray,
    values: np.ndarray,
    *,
    rtol: float = 1e-10,
) -> np.ndarray:
    """Project values onto the column space of matrix."""
    basis = _orthonormal_column_basis(matrix, rtol=rtol)
    if basis.size == 0:
        return np.zeros_like(values, dtype=float)
    return basis @ (basis.T @ values)


def hodge_decomposition(
    b1: np.ndarray,
    b2: np.ndarray,
    values: np.ndarray,
    *,
    rtol: float = 1e-10,
) -> HodgeDecomposition:
    """Decompose an edge signal into gradient, curl, and harmonic parts."""
    edge_values = np.asarray(values, dtype=float)
    if edge_values.shape != (b1.shape[1],):
        raise ValueError(
            f"expected edge values shape {(b1.shape[1],)}, "
            f"received {edge_values.shape}"
        )

    gradient = project_onto_image(b1.T, edge_values, rtol=rtol)
    curl = project_onto_image(b2, edge_values, rtol=rtol)
    harmonic = project_onto_kernel(
        hodge_laplacians(b1, b2).l1,
        edge_values,
    )
    residual = edge_values - gradient - curl - harmonic
    return HodgeDecomposition(
        gradient=gradient,
        curl=curl,
        harmonic=harmonic,
        residual=residual,
    )
