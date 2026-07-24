"""Interpretable direct edge-difference baseline."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from topocycle.descriptors.base import CycleDescriptor
from topocycle.descriptors.missing import MissingDataPolicy, apply_vector_policy, coerce_policy
from topocycle.models.cells import CellId, normalize_id
from topocycle.models.complex import CellComplex
from topocycle.models.results import HarmonicCoordinate
from topocycle.models.sequence import DynamicComplexSequence
from topocycle.models.signals import EdgeSignal, SignalBatch

EdgePair = tuple[CellId, CellId]
DifferenceSpec = EdgePair | tuple[EdgePair, EdgePair]


def _normalized_pair(pair: Sequence[CellId]) -> tuple[str, str]:
    return normalize_id(pair[0]), normalize_id(pair[1])


class DirectDifferenceDescriptor(CycleDescriptor):
    """Return selected edge signals or differences between selected edge signals."""

    def __init__(
        self,
        selections: Iterable[DifferenceSpec] | None = None,
        *,
        missing_policy: MissingDataPolicy | str = MissingDataPolicy.ERROR,
    ) -> None:
        self.selections = (
            None
            if selections is None
            else [self._normalize_selection(value) for value in selections]
        )
        self.missing_policy = coerce_policy(missing_policy)
        self.reference_complex_: CellComplex | None = None

    @staticmethod
    def _normalize_selection(selection: DifferenceSpec) -> DifferenceSpec:
        """Normalize YAML list inputs into the documented tuple forms."""
        if len(selection) != 2:
            raise ValueError("Each direct-difference selection needs two entries")
        if isinstance(selection[0], (tuple, list)):
            return (
                tuple(selection[0]),
                tuple(selection[1]),
            )  # type: ignore[return-value]
        return tuple(selection)  # type: ignore[return-value]

    def fit(
        self,
        complex_or_sequence: CellComplex | DynamicComplexSequence,
        signals: Any = None,
    ) -> DirectDifferenceDescriptor:
        """Record a reference edge space and validate selected pairs."""
        self.reference_complex_ = (
            complex_or_sequence.snapshots[0].complex
            if isinstance(complex_or_sequence, DynamicComplexSequence)
            else complex_or_sequence
        )
        if not isinstance(self.reference_complex_, CellComplex):
            raise TypeError("DirectDifferenceDescriptor.fit expects a complex or sequence")
        if self.selections is None:
            self.selections = [edge.key for edge in self.reference_complex_.edges]
        return self

    @staticmethod
    def _read(mapping: dict[tuple[str, str], float], pair: EdgePair) -> float:
        key = _normalized_pair(pair)
        if key in mapping:
            return mapping[key]
        reverse = (key[1], key[0])
        return -mapping[reverse] if reverse in mapping else np.nan

    def _transform_one(
        self, signal: EdgeSignal | ArrayLike, topology: CellComplex
    ) -> HarmonicCoordinate:
        assert self.selections is not None
        edge_signal = (
            signal if isinstance(signal, EdgeSignal) else EdgeSignal.from_array(topology, signal)
        )
        output: list[float] = []
        for selection in self.selections:
            if len(selection) == 2 and not isinstance(selection[0], tuple):
                output.append(self._read(edge_signal.values, selection))
            else:
                first, second = selection
                output.append(
                    self._read(edge_signal.values, first) - self._read(edge_signal.values, second)
                )
        values, action = apply_vector_policy(output, self.missing_policy)
        if values is None or np.any(~np.isfinite(values)):
            return HarmonicCoordinate(
                np.full(len(output), np.nan),
                False,
                reason=action or "required_edge_absent",
                metadata={"missing_policy": self.missing_policy.value},
            )
        return HarmonicCoordinate(
            values,
            True,
            metadata={"missing_policy": self.missing_policy.value, "missing_action": action},
        )

    def transform(
        self,
        signals: EdgeSignal | ArrayLike | SignalBatch | Iterable[EdgeSignal | ArrayLike],
        topology: CellComplex | DynamicComplexSequence | None = None,
    ) -> HarmonicCoordinate | list[HarmonicCoordinate]:
        """Calculate configured direct features and report absent inputs."""
        if self.reference_complex_ is None:
            if topology is None:
                raise RuntimeError("Descriptor must be fitted before transform")
            self.fit(topology)
        assert self.reference_complex_ is not None
        if isinstance(signals, EdgeSignal) or (
            isinstance(signals, np.ndarray) and signals.ndim == 1
        ):
            current = topology if isinstance(topology, CellComplex) else self.reference_complex_
            return self._transform_one(signals, current)
        if isinstance(signals, SignalBatch):
            signal_list = [
                EdgeSignal.from_array(self.reference_complex_, row) for row in signals.values
            ]
        else:
            signal_list = list(signals)  # type: ignore[arg-type]
        complexes = (
            [snapshot.complex for snapshot in topology.snapshots]
            if isinstance(topology, DynamicComplexSequence)
            else [self.reference_complex_] * len(signal_list)
        )
        if len(signal_list) != len(complexes):
            raise ValueError("Signal and topology counts differ")
        return [
            self._transform_one(signal, complex_)
            for signal, complex_ in zip(signal_list, complexes, strict=True)
        ]

    def metadata(self) -> dict[str, Any]:
        """Return selected feature and missing-policy metadata."""
        return {
            "name": type(self).__name__,
            "missing_policy": self.missing_policy.value,
            "selections": None
            if self.selections is None
            else [str(value) for value in self.selections],
            "fitted": self.reference_complex_ is not None,
        }
