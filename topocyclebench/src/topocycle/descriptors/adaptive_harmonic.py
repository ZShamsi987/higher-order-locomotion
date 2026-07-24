"""Topology-adaptive harmonic cycle descriptor."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from topocycle.decomposition.solvers import masked_least_squares
from topocycle.descriptors.base import CycleDescriptor
from topocycle.descriptors.missing import (
    MissingCallback,
    MissingDataPolicy,
    apply_vector_policy,
    coerce_policy,
    interpolate_batch,
)
from topocycle.models.complex import CellComplex
from topocycle.models.results import HarmonicBasis, HarmonicCoordinate
from topocycle.models.sequence import ComplexSnapshot, DynamicComplexSequence
from topocycle.models.signals import EdgeSignal, SignalBatch
from topocycle.topology.alignment import align_harmonic_bases


class AdaptiveHarmonicDescriptor(CycleDescriptor):
    """Project signals into the active, aligned harmonic space at each step."""

    def __init__(
        self,
        *,
        missing_policy: MissingDataPolicy | str = MissingDataPolicy.ERROR,
        tolerance: float = 1e-10,
        semantic_templates: ArrayLike | dict[str, ArrayLike] | None = None,
        domain_callback: MissingCallback | None = None,
    ) -> None:
        self.missing_policy = coerce_policy(missing_policy)
        self.tolerance = tolerance
        self.semantic_templates = semantic_templates
        self.domain_callback = domain_callback
        self.sequence_: DynamicComplexSequence | None = None
        self._last_values: dict[str, np.ndarray] = {}

    def fit(
        self,
        complex_or_sequence: CellComplex | DynamicComplexSequence,
        signals: Any = None,
    ) -> AdaptiveHarmonicDescriptor:
        """Cache operators and align compatible bases across topology modes."""
        if isinstance(complex_or_sequence, DynamicComplexSequence):
            self.sequence_ = complex_or_sequence
        elif isinstance(complex_or_sequence, CellComplex):
            self.sequence_ = DynamicComplexSequence(
                [ComplexSnapshot(complex_or_sequence, 0)], tolerance=self.tolerance
            )
        else:
            raise TypeError(
                "AdaptiveHarmonicDescriptor.fit expects CellComplex or DynamicComplexSequence"
            )
        self._last_values.clear()
        self._align_semantic_templates()
        return self

    def _align_semantic_templates(self) -> None:
        if self.sequence_ is None or self.semantic_templates is None:
            return
        for snapshot in self.sequence_.snapshots:
            assert snapshot.harmonic_basis is not None
            template_value = (
                self.semantic_templates.get(snapshot.topology_key)
                if isinstance(self.semantic_templates, dict)
                else self.semantic_templates
            )
            if template_value is None:
                continue
            template = np.asarray(template_value, dtype=float)
            alignment = align_harmonic_bases(
                snapshot.harmonic_basis, template, tolerance=self.tolerance * 100
            )
            if alignment.source_dimension != alignment.target_dimension:
                snapshot.metadata.setdefault(
                    "semantic_alignment", alignment.to_dict(include_arrays=False)
                )
                continue
            snapshot.harmonic_basis = HarmonicBasis(
                snapshot.harmonic_basis.vectors @ alignment.transform,
                snapshot.harmonic_basis.edge_ids,
                snapshot.harmonic_basis.eigenvalues,
                snapshot.harmonic_basis.tolerance,
                snapshot.harmonic_basis.method + "+semantic",
                snapshot.harmonic_basis.topology_key,
                snapshot.harmonic_basis.metadata
                | {"semantic_alignment": alignment.to_dict(include_arrays=False)},
            )

    def _coordinate(self, values: np.ndarray, snapshot: ComplexSnapshot) -> HarmonicCoordinate:
        assert snapshot.harmonic_basis is not None
        basis = snapshot.harmonic_basis
        if basis.dimension == 0:
            return HarmonicCoordinate(
                np.empty(0),
                True,
                snapshot.topology_key,
                snapshot.timestamp,
                0.0,
                float(np.linalg.norm(values[np.isfinite(values)])),
                reason="topology_has_no_harmonic_component",
                metadata={"missing_policy": self.missing_policy.value, "beta_1": 0},
            )
        previous = self._last_values.get(snapshot.topology_key)
        resolved, action = apply_vector_policy(
            values,
            self.missing_policy,
            previous=previous,
            callback=self.domain_callback,
        )
        if resolved is None:
            return HarmonicCoordinate(
                np.full(basis.dimension, np.nan),
                False,
                snapshot.topology_key,
                snapshot.timestamp,
                reason=action,
                metadata={"missing_policy": self.missing_policy.value, "beta_1": basis.dimension},
            )
        if self.missing_policy == MissingDataPolicy.MASKED_LEAST_SQUARES and np.any(
            ~np.isfinite(resolved)
        ):
            coordinates, defined, reason = masked_least_squares(
                basis.vectors, resolved, tolerance=self.tolerance
            )
            if not defined:
                return HarmonicCoordinate(
                    coordinates,
                    False,
                    snapshot.topology_key,
                    snapshot.timestamp,
                    reason=reason,
                    metadata={
                        "missing_policy": self.missing_policy.value,
                        "beta_1": basis.dimension,
                    },
                )
            observed = np.isfinite(resolved)
            projection = basis.vectors @ coordinates
            error = float(np.linalg.norm(resolved[observed] - projection[observed]))
        else:
            if np.any(~np.isfinite(resolved)):
                return HarmonicCoordinate(
                    np.full(basis.dimension, np.nan),
                    False,
                    snapshot.topology_key,
                    snapshot.timestamp,
                    reason="unresolved_missing_values",
                    metadata={"missing_policy": self.missing_policy.value},
                )
            coordinates, projection = basis.project(resolved)
            error = float(np.linalg.norm(resolved - projection))
            self._last_values[snapshot.topology_key] = resolved.copy()
        return HarmonicCoordinate(
            coordinates,
            True,
            snapshot.topology_key,
            snapshot.timestamp,
            float(coordinates @ coordinates),
            error,
            metadata={
                "missing_policy": self.missing_policy.value,
                "missing_action": action,
                "beta_1": basis.dimension,
                "basis_method": basis.method,
            },
        )

    @staticmethod
    def _signal_array(signal: EdgeSignal | ArrayLike, snapshot: ComplexSnapshot) -> np.ndarray:
        if isinstance(signal, EdgeSignal):
            return signal.to_array(snapshot.complex)
        return np.asarray(signal, dtype=float).reshape(-1)

    def transform(
        self,
        signals: EdgeSignal | ArrayLike | SignalBatch | Iterable[EdgeSignal | ArrayLike],
        topology: CellComplex | DynamicComplexSequence | None = None,
    ) -> HarmonicCoordinate | list[HarmonicCoordinate]:
        """Project signals using their matching active topology."""
        if topology is not None:
            self.fit(topology)
        if self.sequence_ is None:
            raise RuntimeError("Descriptor must be fitted before transform")
        snapshots = self.sequence_.snapshots
        if isinstance(signals, EdgeSignal) or (
            isinstance(signals, np.ndarray) and signals.ndim == 1
        ):
            if len(snapshots) != 1:
                raise ValueError("A dynamic sequence requires one signal per snapshot")
            return self._coordinate(self._signal_array(signals, snapshots[0]), snapshots[0])

        if isinstance(signals, SignalBatch):
            if len(signals.values) != len(snapshots):
                raise ValueError("Signal sample and snapshot counts differ")
            index = {edge_id: i for i, edge_id in enumerate(signals.edge_ids)}
            arrays = [
                np.array(
                    [
                        row[index[edge_id]] if edge_id in index else np.nan
                        for edge_id in snapshot.complex.edge_ids
                    ]
                )
                for row, snapshot in zip(signals.values, snapshots, strict=True)
            ]
        else:
            signal_list = list(signals)  # type: ignore[arg-type]
            if len(signal_list) != len(snapshots):
                raise ValueError("Signal and snapshot counts differ")
            arrays = [
                self._signal_array(signal, snapshot)
                for signal, snapshot in zip(signal_list, snapshots, strict=True)
            ]
        if self.missing_policy == MissingDataPolicy.LINEAR_INTERPOLATION:
            if len({array.shape for array in arrays}) != 1:
                raise ValueError("Linear interpolation requires an unchanged active edge dimension")
            interpolated = interpolate_batch(np.vstack(arrays))
            original_policy = self.missing_policy
            self.missing_policy = MissingDataPolicy.ERROR
            try:
                results = [
                    self._coordinate(row, snapshot)
                    for row, snapshot in zip(interpolated, snapshots, strict=True)
                ]
                for result in results:
                    result.metadata["missing_policy"] = original_policy.value
                    result.metadata["missing_action"] = "linear_interpolation"
                return results
            finally:
                self.missing_policy = original_policy
        return [
            self._coordinate(array, snapshot)
            for array, snapshot in zip(arrays, snapshots, strict=True)
        ]

    def metadata(self) -> dict[str, Any]:
        """Return descriptor configuration and fitted topology metadata."""
        return {
            "name": type(self).__name__,
            "missing_policy": self.missing_policy.value,
            "tolerance": self.tolerance,
            "semantic_alignment": self.semantic_templates is not None,
            "fitted": self.sequence_ is not None,
            "topology_modes": [] if self.sequence_ is None else list(self.sequence_.topology_modes),
            "topology_transitions": 0
            if self.sequence_ is None
            else len(self.sequence_.transitions),
        }
