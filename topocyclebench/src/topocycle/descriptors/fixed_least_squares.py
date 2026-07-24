"""Fixed full-graph least-squares cycle baseline."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import scipy.linalg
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
from topocycle.models.results import HarmonicCoordinate
from topocycle.models.sequence import DynamicComplexSequence
from topocycle.models.signals import EdgeSignal, SignalBatch
from topocycle.topology.homology import harmonic_basis


class FixedLeastSquaresCycleDescriptor(CycleDescriptor):
    """Estimate coordinates against one fixed edge-by-cycle design matrix."""

    def __init__(
        self,
        cycle_matrix: ArrayLike | None = None,
        *,
        edge_ids: Iterable[str] | None = None,
        missing_policy: MissingDataPolicy | str = MissingDataPolicy.ERROR,
        tolerance: float = 1e-10,
        domain_callback: MissingCallback | None = None,
    ) -> None:
        self.cycle_matrix = None if cycle_matrix is None else np.asarray(cycle_matrix, dtype=float)
        self.edge_ids = None if edge_ids is None else tuple(map(str, edge_ids))
        self.missing_policy = coerce_policy(missing_policy)
        self.tolerance = tolerance
        self.domain_callback = domain_callback
        self.reference_complex_: CellComplex | None = None
        self._last_values: np.ndarray | None = None

    def fit(
        self,
        complex_or_sequence: CellComplex | DynamicComplexSequence,
        signals: Any = None,
    ) -> FixedLeastSquaresCycleDescriptor:
        """Set the immutable reference edge space and cycle design."""
        reference = (
            max(
                complex_or_sequence.snapshots,
                key=lambda snapshot: (
                    len(snapshot.complex.edges),
                    snapshot.beta_1,
                    -len(snapshot.complex.faces),
                ),
            ).complex
            if isinstance(complex_or_sequence, DynamicComplexSequence)
            else complex_or_sequence
        )
        if not isinstance(reference, CellComplex):
            raise TypeError("FixedLeastSquaresCycleDescriptor.fit expects a complex or sequence")
        self.reference_complex_ = reference
        if self.cycle_matrix is None:
            self.cycle_matrix = harmonic_basis(reference, self.tolerance).vectors
        if self.cycle_matrix.ndim != 2:
            raise ValueError("cycle_matrix must have edge rows and cycle columns")
        if self.edge_ids is None:
            self.edge_ids = reference.edge_ids
        if len(self.edge_ids) != self.cycle_matrix.shape[0]:
            raise ValueError("Fixed cycle-matrix rows and edge IDs differ")
        self._last_values = None
        return self

    def _array(self, signal: EdgeSignal | ArrayLike, topology: CellComplex | None) -> np.ndarray:
        assert self.edge_ids is not None
        if isinstance(signal, EdgeSignal):
            if self.reference_complex_ is None:
                raise RuntimeError("Descriptor is not fitted")
            return signal.to_array(self.reference_complex_)
        values = np.asarray(signal, dtype=float).reshape(-1)
        if topology is None or tuple(topology.edge_ids) == self.edge_ids:
            if len(values) != len(self.edge_ids):
                raise ValueError("Signal length differs from fixed edge space")
            return values
        active_index = {edge_id: index for index, edge_id in enumerate(topology.edge_ids)}
        return np.array(
            [
                values[active_index[edge_id]] if edge_id in active_index else np.nan
                for edge_id in self.edge_ids
            ]
        )

    def _coordinate(self, values: np.ndarray, timestamp: Any = None) -> HarmonicCoordinate:
        assert self.cycle_matrix is not None
        resolved, action = apply_vector_policy(
            values,
            self.missing_policy,
            previous=self._last_values,
            callback=self.domain_callback,
        )
        dimension = self.cycle_matrix.shape[1]
        if resolved is None:
            return HarmonicCoordinate(
                np.full(dimension, np.nan),
                False,
                timestamp=timestamp,
                reason=action,
                metadata={"missing_policy": self.missing_policy.value, "fixed_edge_space": True},
            )
        if np.any(~np.isfinite(resolved)):
            coefficients, defined, reason = masked_least_squares(
                self.cycle_matrix, resolved, tolerance=self.tolerance
            )
            observed = np.isfinite(resolved)
            error = (
                float(
                    np.linalg.norm(
                        resolved[observed] - (self.cycle_matrix @ coefficients)[observed]
                    )
                )
                if defined
                else None
            )
            return HarmonicCoordinate(
                coefficients,
                defined,
                timestamp=timestamp,
                projection_error=error,
                reason=reason,
                metadata={"missing_policy": self.missing_policy.value, "fixed_edge_space": True},
            )
        coefficients, *_ = scipy.linalg.lstsq(
            self.cycle_matrix, resolved, cond=self.tolerance, lapack_driver="gelsd"
        )
        reconstruction = self.cycle_matrix @ coefficients
        self._last_values = resolved.copy()
        return HarmonicCoordinate(
            coefficients,
            True,
            timestamp=timestamp,
            harmonic_energy=float(reconstruction @ reconstruction),
            projection_error=float(np.linalg.norm(resolved - reconstruction)),
            metadata={
                "missing_policy": self.missing_policy.value,
                "missing_action": action,
                "fixed_edge_space": True,
            },
        )

    def transform(
        self,
        signals: EdgeSignal | ArrayLike | SignalBatch | Iterable[EdgeSignal | ArrayLike],
        topology: CellComplex | DynamicComplexSequence | None = None,
    ) -> HarmonicCoordinate | list[HarmonicCoordinate]:
        """Estimate fixed coordinates; absent reference edges follow the configured policy."""
        if self.reference_complex_ is None:
            if topology is None:
                raise RuntimeError("Descriptor must be fitted before transform")
            self.fit(topology)
        if isinstance(topology, DynamicComplexSequence):
            topologies = [snapshot.complex for snapshot in topology.snapshots]
            timestamps = [snapshot.timestamp for snapshot in topology.snapshots]
        else:
            topologies, timestamps = None, None

        if isinstance(signals, EdgeSignal) or (
            isinstance(signals, np.ndarray) and signals.ndim == 1
        ):
            current = topology if isinstance(topology, CellComplex) else self.reference_complex_
            return self._coordinate(self._array(signals, current))
        if isinstance(signals, SignalBatch):
            raw = [row for row in signals.values]
            batch_edge_ids = signals.edge_ids
            assert self.edge_ids is not None
            index = {edge_id: i for i, edge_id in enumerate(batch_edge_ids)}
            arrays = [
                np.array([row[index[eid]] if eid in index else np.nan for eid in self.edge_ids])
                for row in raw
            ]
        else:
            signal_list = list(signals)  # type: ignore[arg-type]
            if topologies is not None and len(signal_list) != len(topologies):
                raise ValueError("Signal and topology snapshot counts differ")
            arrays = [
                self._array(signal, None if topologies is None else topologies[index])
                for index, signal in enumerate(signal_list)
            ]
        if self.missing_policy == MissingDataPolicy.LINEAR_INTERPOLATION:
            interpolated = interpolate_batch(np.vstack(arrays))
            policy = self.missing_policy
            self.missing_policy = MissingDataPolicy.ERROR
            try:
                results = [
                    self._coordinate(row, None if timestamps is None else timestamps[index])
                    for index, row in enumerate(interpolated)
                ]
            finally:
                self.missing_policy = policy
            for result in results:
                result.metadata.update(
                    missing_policy=policy.value, missing_action="linear_interpolation"
                )
            return results
        return [
            self._coordinate(array, None if timestamps is None else timestamps[index])
            for index, array in enumerate(arrays)
        ]

    def metadata(self) -> dict[str, Any]:
        """Return fixed-design configuration and state."""
        return {
            "name": type(self).__name__,
            "missing_policy": self.missing_policy.value,
            "tolerance": self.tolerance,
            "fixed_edge_ids": [] if self.edge_ids is None else list(self.edge_ids),
            "cycle_dimension": None if self.cycle_matrix is None else self.cycle_matrix.shape[1],
            "fitted": self.reference_complex_ is not None,
        }
