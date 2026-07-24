"""Explicit missing-edge policies shared by descriptors."""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from topocycle.exceptions import SignalValidationError


class MissingDataPolicy(StrEnum):
    """Supported, auditable missing-data behavior."""

    ERROR = "error"
    DROP_SAMPLE = "drop_sample"
    ZERO_FILL = "zero_fill"
    LAST_VALUE = "last_value"
    LINEAR_INTERPOLATION = "linear_interpolation"
    MASKED_LEAST_SQUARES = "masked_least_squares"
    DOMAIN_CALLBACK = "domain_callback"


MissingCallback = Callable[[NDArray[np.float64], NDArray[np.bool_]], ArrayLike]


def coerce_policy(value: MissingDataPolicy | str) -> MissingDataPolicy:
    """Parse a missing-data policy or raise with supported choices."""
    try:
        return value if isinstance(value, MissingDataPolicy) else MissingDataPolicy(value)
    except ValueError as error:
        choices = ", ".join(policy.value for policy in MissingDataPolicy)
        raise ValueError(
            f"Unknown missing-data policy {value!r}; choose one of {choices}"
        ) from error


def apply_vector_policy(
    values: ArrayLike,
    policy: MissingDataPolicy | str,
    *,
    previous: ArrayLike | None = None,
    callback: MissingCallback | None = None,
) -> tuple[NDArray[np.float64] | None, str | None]:
    """Apply a policy that can be resolved on one sample.

    ``masked_least_squares`` deliberately leaves NaNs in place for the caller's
    design-aware solver. ``linear_interpolation`` must be applied to a batch.
    """
    selected = coerce_policy(policy)
    array = np.asarray(values, dtype=float).reshape(-1).copy()
    missing = ~np.isfinite(array)
    if not np.any(missing):
        return array, None
    if selected == MissingDataPolicy.ERROR:
        raise SignalValidationError(
            f"Signal has {int(missing.sum())} missing active edge value(s) under policy='error'"
        )
    if selected == MissingDataPolicy.DROP_SAMPLE:
        return None, "sample_dropped_missing_values"
    if selected == MissingDataPolicy.ZERO_FILL:
        array[missing] = 0.0
        return array, "zero_filled"
    if selected == MissingDataPolicy.LAST_VALUE:
        if previous is None:
            return None, "last_value_unavailable"
        previous_array = np.asarray(previous, dtype=float).reshape(-1)
        if previous_array.shape != array.shape or np.any(~np.isfinite(previous_array[missing])):
            return None, "last_value_unavailable"
        array[missing] = previous_array[missing]
        return array, "last_value_filled"
    if selected == MissingDataPolicy.DOMAIN_CALLBACK:
        if callback is None:
            raise SignalValidationError("policy='domain_callback' requires a callback")
        filled = np.asarray(callback(array.copy(), ~missing), dtype=float).reshape(-1)
        if filled.shape != array.shape or np.any(~np.isfinite(filled)):
            raise SignalValidationError("Domain callback must return a finite, same-shaped signal")
        return filled, "domain_callback_filled"
    if selected == MissingDataPolicy.LINEAR_INTERPOLATION:
        raise SignalValidationError(
            "linear_interpolation requires a SignalBatch so neighboring samples are available"
        )
    return array, "masked_least_squares"


def interpolate_batch(values: ArrayLike) -> NDArray[np.float64]:
    """Linearly interpolate each edge over sample index without extrapolation."""
    matrix = np.asarray(values, dtype=float).copy()
    if matrix.ndim != 2:
        raise ValueError("Linear interpolation expects a samples x edges matrix")
    sample_index = np.arange(matrix.shape[0])
    for edge_index in range(matrix.shape[1]):
        column = matrix[:, edge_index]
        observed = np.isfinite(column)
        if observed.sum() < 2:
            continue
        first, last = sample_index[observed][[0, -1]]
        inside = (~observed) & (sample_index >= first) & (sample_index <= last)
        column[inside] = np.interp(sample_index[inside], sample_index[observed], column[observed])
    return matrix
