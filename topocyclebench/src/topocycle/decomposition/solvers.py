"""Numerically stable projection and masked least-squares solvers."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray


def least_squares_projection(
    matrix: sp.spmatrix | ArrayLike,
    signal: ArrayLike,
    *,
    tolerance: float = 1e-10,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project a signal onto a matrix column space using SVD least squares."""
    design = cast(Any, matrix).toarray() if sp.issparse(matrix) else np.asarray(matrix, dtype=float)
    values = np.asarray(signal, dtype=float).reshape(-1)
    if design.shape[0] != values.shape[0]:
        raise ValueError("Least-squares design rows and signal length differ")
    if design.shape[1] == 0:
        return np.empty(0), np.zeros_like(values)
    coefficients, *_ = scipy.linalg.lstsq(design, values, cond=tolerance, lapack_driver="gelsd")
    return coefficients, design @ coefficients


def masked_least_squares(
    design: ArrayLike,
    signal: ArrayLike,
    mask: ArrayLike | None = None,
    *,
    tolerance: float = 1e-10,
) -> tuple[NDArray[np.float64], bool, str | None]:
    """Estimate coefficients from observed rows only.

    An estimate is defined only when the observed design has full column rank.
    """
    matrix = np.asarray(design, dtype=float)
    values = np.asarray(signal, dtype=float).reshape(-1)
    observed = np.isfinite(values) if mask is None else np.asarray(mask, dtype=bool).reshape(-1)
    observed &= np.isfinite(values)
    if matrix.shape[0] != len(values) or len(observed) != len(values):
        raise ValueError("Masked least-squares dimensions differ")
    if matrix.shape[1] == 0:
        return np.empty(0), True, None
    observed_matrix = matrix[observed]
    observed_values = values[observed]
    if observed_matrix.shape[0] < matrix.shape[1]:
        return np.full(matrix.shape[1], np.nan), False, "too_few_observed_edges"
    singular = scipy.linalg.svdvals(observed_matrix)
    threshold = tolerance * max(observed_matrix.shape) * (singular[0] if singular.size else 1.0)
    if int(np.count_nonzero(singular > threshold)) < matrix.shape[1]:
        return np.full(matrix.shape[1], np.nan), False, "rank_deficient_observed_design"
    coefficients, *_ = scipy.linalg.lstsq(
        observed_matrix, observed_values, cond=tolerance, lapack_driver="gelsd"
    )
    return coefficients, True, None
