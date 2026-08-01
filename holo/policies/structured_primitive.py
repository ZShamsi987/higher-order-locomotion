"""Optional structured primitive field, additive to primitive's learned embedding.

The existing one-hot/intensity observation remains the authoritative primitive input.
This helper only appends a registered per-joint field supplied by the caller;
it never replaces, re-encodes, or silently hand-designs the learned primitive
embedding.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class StructuredPrimitiveFieldSpec:
    values: tuple[tuple[tuple[float, ...], ...], ...]
    scale_by_intensity: bool = True
    version: str = "optional-structured-primitive-field-v1"

    def __post_init__(self) -> None:
        array = np.asarray(self.values, dtype=float)
        if array.ndim != 3 or array.shape[1] != 12 or array.shape[2] < 1:
            raise ValueError("structured primitive values must have shape (P, 12, D)")
        if not np.isfinite(array).all():
            raise ValueError("structured primitive field must be finite")

    @property
    def number_of_primitives(self) -> int:
        return len(self.values)

    @property
    def field_dimension(self) -> int:
        return len(self.values[0][0])

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(
                {"version": self.version, "values": self.values,
                 "scale_by_intensity": self.scale_by_intensity},
                sort_keys=True, separators=(",", ":"), allow_nan=False,
            ).encode()
        ).hexdigest()


def append_structured_primitive_field(
    existing_observation: np.ndarray,
    primitive_id: int,
    intensity: float,
    spec: StructuredPrimitiveFieldSpec,
) -> np.ndarray:
    """Append the field while preserving the existing observation bit-for-bit."""

    observation = np.asarray(existing_observation, dtype=np.float32)
    if observation.ndim != 2 or observation.shape[0] != 12:
        raise ValueError("primitive observation must have twelve joint rows")
    if not 0 <= primitive_id < spec.number_of_primitives:
        raise ValueError("primitive id is outside the structured field table")
    field = np.asarray(spec.values[primitive_id], dtype=np.float32)
    if spec.scale_by_intensity:
        field = field * np.float32(intensity)
    return np.concatenate((observation, field), axis=-1)


__all__ = ["StructuredPrimitiveFieldSpec", "append_structured_primitive_field"]
