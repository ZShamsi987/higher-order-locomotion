"""Edge-signal and observation models."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from topocycle.exceptions import SignalValidationError
from topocycle.models.cells import CellId, normalize_id
from topocycle.models.complex import CellComplex


def _edge_key(value: tuple[CellId, CellId] | Sequence[CellId] | str) -> tuple[str, str]:
    if isinstance(value, str):
        if "->" not in value:
            raise SignalValidationError(f"String edge keys must use 'source->target': {value!r}")
        source, target = value.split("->", 1)
        return normalize_id(source), normalize_id(target)
    if len(value) != 2:
        raise SignalValidationError(f"Edge signal keys need two endpoints: {value!r}")
    return normalize_id(value[0]), normalize_id(value[1])


@dataclass(frozen=True)
class ObservationMask:
    """Boolean edge-observation mask in a declared edge order."""

    observed: NDArray[np.bool_]
    edge_ids: tuple[str, ...] = ()

    def __init__(self, observed: ArrayLike, edge_ids: Iterable[str] = ()) -> None:
        values = np.asarray(observed, dtype=bool).reshape(-1)
        ids = tuple(map(str, edge_ids))
        if ids and len(ids) != len(values):
            raise SignalValidationError("Observation mask and edge ID lengths differ")
        object.__setattr__(self, "observed", values)
        object.__setattr__(self, "edge_ids", ids)

    @classmethod
    def all(cls, complex_: CellComplex) -> ObservationMask:
        """Create a fully observed mask for a complex."""
        return cls(np.ones(len(complex_.edges), dtype=bool), complex_.edge_ids)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {"observed": self.observed.tolist(), "edge_ids": list(self.edge_ids)}


@dataclass
class EdgeSignal:
    """A single oriented edge signal.

    Mapping inputs are orientation aware: a value supplied for the reverse of a
    complex edge is negated when converted to that complex's edge order.
    """

    values: dict[tuple[str, str], float]
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[Any, float],
        metadata: Mapping[str, Any] | None = None,
    ) -> EdgeSignal:
        """Build an edge signal from endpoint-pair values."""
        return cls(
            {_edge_key(key): float(value) for key, value in values.items()}, dict(metadata or {})
        )

    @classmethod
    def from_array(
        cls,
        complex_: CellComplex,
        values: ArrayLike,
        metadata: Mapping[str, Any] | None = None,
    ) -> EdgeSignal:
        """Build a signal by associating an array with complex edge order."""
        array = np.asarray(values, dtype=float).reshape(-1)
        if len(array) != len(complex_.edges):
            raise SignalValidationError(
                f"Expected {len(complex_.edges)} edge values, received {len(array)}"
            )
        return cls.from_mapping(
            {edge.key: array[index] for index, edge in enumerate(complex_.edges)}, metadata
        )

    def to_array(
        self,
        complex_: CellComplex,
        *,
        missing_value: float = np.nan,
    ) -> NDArray[np.float64]:
        """Return values in complex edge order, respecting reverse orientation."""
        result = np.full(len(complex_.edges), missing_value, dtype=float)
        for index, edge in enumerate(complex_.edges):
            if edge.key in self.values:
                result[index] = self.values[edge.key]
            else:
                reverse = (str(edge.target), str(edge.source))
                if reverse in self.values:
                    result[index] = -self.values[reverse]
        return result

    def observation_mask(self, complex_: CellComplex) -> ObservationMask:
        """Return the finite-value observation mask in complex edge order."""
        return ObservationMask(np.isfinite(self.to_array(complex_)), complex_.edge_ids)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "values": [
                {"source": key[0], "target": key[1], "value": value}
                for key, value in self.values.items()
            ],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EdgeSignal:
        """Reconstruct an edge signal from :meth:`to_dict` output."""
        entries = value.get("values", [])
        return cls.from_mapping(
            {(entry["source"], entry["target"]): entry["value"] for entry in entries},
            value.get("metadata", {}),
        )


@dataclass
class SignalBatch:
    """A time-major batch of edge signals in a declared edge order."""

    values: NDArray[np.float64]
    edge_ids: tuple[str, ...]
    timestamps: NDArray[np.float64] | None = None
    observation_masks: NDArray[np.bool_] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=float)
        if self.values.ndim == 1:
            self.values = self.values[None, :]
        if self.values.ndim != 2 or self.values.shape[1] != len(self.edge_ids):
            raise SignalValidationError("SignalBatch must be samples x declared edge IDs")
        if self.timestamps is not None:
            self.timestamps = np.asarray(self.timestamps, dtype=float).reshape(-1)
            if len(self.timestamps) != len(self.values):
                raise SignalValidationError("Timestamp and sample counts differ")
        if self.observation_masks is None:
            self.observation_masks = np.isfinite(self.values)
        else:
            self.observation_masks = np.asarray(self.observation_masks, dtype=bool)
            if self.observation_masks.shape != self.values.shape:
                raise SignalValidationError("Observation masks must match signal batch shape")

    @classmethod
    def from_signals(cls, complex_: CellComplex, signals: Iterable[EdgeSignal]) -> SignalBatch:
        """Stack signals in the complex's edge order."""
        values = np.vstack([signal.to_array(complex_) for signal in signals])
        return cls(values, complex_.edge_ids)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation for small batches."""
        assert self.observation_masks is not None
        return {
            "values": self.values.tolist(),
            "edge_ids": list(self.edge_ids),
            "timestamps": None if self.timestamps is None else self.timestamps.tolist(),
            "observation_masks": self.observation_masks.tolist(),
            "metadata": dict(self.metadata),
        }
