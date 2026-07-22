"""Dynamic topology snapshots, caching, transitions, and projection."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from topocycle.models.complex import CellComplex
from topocycle.models.results import BasisAlignmentResult, HarmonicBasis, HarmonicCoordinate
from topocycle.models.signals import EdgeSignal, ObservationMask, SignalBatch
from topocycle.topology.alignment import align_bases_on_union
from topocycle.topology.cache import OperatorBundle, OperatorCache


@dataclass
class ComplexSnapshot:
    """One active complex, observation mask, and its derived operators."""

    complex: CellComplex
    timestamp: float | int | str
    observation_mask: ObservationMask | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    operator_bundle: OperatorBundle | None = field(default=None, init=False, repr=False)
    harmonic_basis: HarmonicBasis | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.observation_mask is None:
            self.observation_mask = ObservationMask.all(self.complex)
        elif len(self.observation_mask.observed) != len(self.complex.edges):
            raise ValueError("Snapshot observation mask and active edge counts differ")

    @property
    def topology_key(self) -> str:
        """Return the stable active-topology identifier."""
        return self.complex.topology_key

    @property
    def beta_1(self) -> int:
        """Return the first Betti number after sequence preparation."""
        if self.harmonic_basis is None:
            raise RuntimeError("Snapshot has not been prepared by a DynamicComplexSequence")
        return self.harmonic_basis.dimension

    def prepare(self, cache: OperatorCache) -> None:
        """Attach validated, cached operators and the raw harmonic basis."""
        self.operator_bundle = cache.get(self.complex)
        self.harmonic_basis = self.operator_bundle.basis

    def to_dict(self, *, include_operators: bool = False) -> dict[str, Any]:
        """Return a JSON-compatible snapshot description."""
        assert self.observation_mask is not None
        result: dict[str, Any] = {
            "timestamp": self.timestamp,
            "complex": self.complex.to_dict(),
            "observation_mask": self.observation_mask.to_dict(),
            "topology_key": self.topology_key,
            "beta_1": None if self.harmonic_basis is None else self.beta_1,
            "harmonic_basis": None
            if self.harmonic_basis is None
            else self.harmonic_basis.to_dict(include_arrays=include_operators),
            "metadata": dict(self.metadata),
        }
        if include_operators and self.operator_bundle is not None:
            operators = self.operator_bundle.operators
            result["operators"] = {
                name: getattr(operators, name).toarray().tolist()
                for name in ("b1", "b2", "l0", "l1", "l2")
            }
        return result


@dataclass
class TopologyTransition:
    """Detected changes and alignment between consecutive snapshots."""

    previous_index: int
    current_index: int
    previous_timestamp: float | int | str
    current_timestamp: float | int | str
    changes: tuple[str, ...]
    previous_beta_1: int
    current_beta_1: int
    alignment: BasisAlignmentResult | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible transition report."""
        return {
            "previous_index": self.previous_index,
            "current_index": self.current_index,
            "previous_timestamp": self.previous_timestamp,
            "current_timestamp": self.current_timestamp,
            "changes": list(self.changes),
            "previous_beta_1": self.previous_beta_1,
            "current_beta_1": self.current_beta_1,
            "alignment": None
            if self.alignment is None
            else self.alignment.to_dict(include_arrays=False),
        }


@dataclass
class DynamicComplexSequence:
    """Prepared sequence of topology snapshots with basis tracking."""

    snapshots: list[ComplexSnapshot]
    tolerance: float = 1e-10
    align_bases: bool = True
    cache: OperatorCache | None = None
    transitions: list[TopologyTransition] = field(default_factory=list, init=False)

    def __init__(
        self,
        snapshots: Iterable[ComplexSnapshot],
        *,
        tolerance: float = 1e-10,
        align_bases: bool = True,
        cache: OperatorCache | None = None,
    ) -> None:
        self.snapshots = list(snapshots)
        self.tolerance = tolerance
        self.align_bases = align_bases
        self.cache = cache or OperatorCache(tolerance)
        self.transitions = []
        if not self.snapshots:
            raise ValueError("A dynamic complex sequence requires at least one snapshot")
        self._prepare()

    def _prepare(self) -> None:
        assert self.cache is not None
        for snapshot in self.snapshots:
            snapshot.prepare(self.cache)
        for index in range(1, len(self.snapshots)):
            previous, current = self.snapshots[index - 1], self.snapshots[index]
            changes = self._detect_changes(previous, current)
            alignment = None
            if self.align_bases:
                assert previous.harmonic_basis is not None and current.harmonic_basis is not None
                alignment = align_bases_on_union(
                    current.harmonic_basis, previous.harmonic_basis, tolerance=self.tolerance * 100
                )
                if current.beta_1 == previous.beta_1 and current.beta_1 > 0:
                    aligned_vectors = current.harmonic_basis.vectors @ alignment.transform
                    current.harmonic_basis = HarmonicBasis(
                        aligned_vectors,
                        current.complex.edge_ids,
                        current.harmonic_basis.eigenvalues,
                        current.harmonic_basis.tolerance,
                        current.harmonic_basis.method + "+aligned",
                        current.topology_key,
                        current.harmonic_basis.metadata
                        | {"alignment": alignment.to_dict(include_arrays=False)},
                    )
            self.transitions.append(
                TopologyTransition(
                    index - 1,
                    index,
                    previous.timestamp,
                    current.timestamp,
                    changes,
                    previous.beta_1,
                    current.beta_1,
                    alignment,
                )
            )

    @staticmethod
    def _detect_changes(previous: ComplexSnapshot, current: ComplexSnapshot) -> tuple[str, ...]:
        changes: list[str] = []
        if previous.topology_key == current.topology_key:
            changes.append("topology_unchanged")
            assert previous.observation_mask is not None
            assert current.observation_mask is not None
            if not np.array_equal(
                previous.observation_mask.observed, current.observation_mask.observed
            ):
                changes.append("observations_changed")
        else:
            if set(previous.complex.node_ids) != set(current.complex.node_ids):
                changes.append("nodes_changed")
            if set(previous.complex.edge_ids) != set(current.complex.edge_ids):
                changes.append("edges_changed")
            if set(previous.complex.face_ids) != set(current.complex.face_ids):
                changes.append("faces_changed")
        if current.beta_1 > previous.beta_1:
            changes.append("harmonic_birth")
        elif current.beta_1 < previous.beta_1:
            changes.append("harmonic_death")
        elif current.beta_1 > 0 and previous.topology_key != current.topology_key:
            changes.append("basis_changed_dimension_preserved")
        if current.beta_1 == 0:
            changes.append("no_harmonic_component")
        return tuple(changes)

    @property
    def topology_changed(self) -> bool:
        """Whether at least one transition changed cells, not only observations."""
        return any(
            "topology_unchanged" not in transition.changes for transition in self.transitions
        )

    @property
    def topology_modes(self) -> tuple[str, ...]:
        """Return stable unique topology keys in first-seen order."""
        return tuple(dict.fromkeys(snapshot.topology_key for snapshot in self.snapshots))

    def project(
        self,
        signals: SignalBatch | Iterable[EdgeSignal],
    ) -> list[HarmonicCoordinate]:
        """Project one edge signal per snapshot without undocumented imputation."""
        if isinstance(signals, SignalBatch):
            if len(signals.values) != len(self.snapshots):
                raise ValueError("Signal sample and topology snapshot counts differ")
            source_edge_index = {edge_id: index for index, edge_id in enumerate(signals.edge_ids)}
            arrays = []
            for row, snapshot in zip(signals.values, self.snapshots, strict=True):
                arrays.append(
                    np.array(
                        [
                            row[source_edge_index[edge_id]]
                            if edge_id in source_edge_index
                            else np.nan
                            for edge_id in snapshot.complex.edge_ids
                        ]
                    )
                )
        else:
            signal_list = list(signals)
            if len(signal_list) != len(self.snapshots):
                raise ValueError("Signal and topology snapshot counts differ")
            arrays = [
                signal.to_array(snapshot.complex)
                for signal, snapshot in zip(signal_list, self.snapshots, strict=True)
            ]

        results: list[HarmonicCoordinate] = []
        for values, snapshot in zip(arrays, self.snapshots, strict=True):
            assert snapshot.harmonic_basis is not None
            assert snapshot.observation_mask is not None
            observed = snapshot.observation_mask.observed & np.isfinite(values)
            if not np.all(observed):
                results.append(
                    HarmonicCoordinate(
                        np.full(snapshot.beta_1, np.nan),
                        False,
                        snapshot.topology_key,
                        snapshot.timestamp,
                        reason="missing_active_edge_values",
                        metadata={
                            "observed_edges": int(observed.sum()),
                            "active_edges": len(values),
                        },
                    )
                )
                continue
            coordinates, projection = snapshot.harmonic_basis.project(values)
            results.append(
                HarmonicCoordinate(
                    coordinates,
                    True,
                    snapshot.topology_key,
                    snapshot.timestamp,
                    float(projection @ projection),
                    float(np.linalg.norm(values - projection)),
                    metadata={"beta_1": snapshot.beta_1},
                )
            )
        return results

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible sequence description."""
        assert self.cache is not None
        return {
            "snapshots": [snapshot.to_dict() for snapshot in self.snapshots],
            "transitions": [transition.to_dict() for transition in self.transitions],
            "topology_modes": list(self.topology_modes),
            "topology_changed": self.topology_changed,
            "cache": {
                "entries": len(self.cache),
                "hits": self.cache.hits,
                "misses": self.cache.misses,
            },
        }
