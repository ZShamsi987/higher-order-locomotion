"""Reproducible coupled-phase-oscillator adapter."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from topocycle.adapters.base import AdapterOutput, DomainAdapter
from topocycle.models.cells import CellId, OrientedFace, normalize_id
from topocycle.models.complex import CellComplex
from topocycle.models.sequence import ComplexSnapshot, DynamicComplexSequence
from topocycle.models.signals import EdgeSignal, ObservationMask


def wrap_phase(value: ArrayLike) -> np.ndarray:
    """Wrap angles to ``[-pi, pi)``."""
    array = np.asarray(value, dtype=float)
    return (array + np.pi) % (2 * np.pi) - np.pi


class SyntheticOscillatorAdapter(DomainAdapter):
    """Generate coupled oscillator networks and oriented relative-phase signals."""

    def __init__(
        self,
        nodes: Iterable[CellId] | int = 6,
        edges: Iterable[Sequence[CellId]] | None = None,
        faces: Iterable[Sequence[CellId] | OrientedFace] = (),
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        node_values = list(range(nodes)) if isinstance(nodes, int) else list(nodes)
        if edges is None:
            edges = [
                (node_values[index], node_values[(index + 1) % len(node_values)])
                for index in range(len(node_values))
            ]
        self.base_complex = CellComplex(node_values, edges, faces, metadata)

    def initial_phases(self, state: str) -> np.ndarray:
        """Return a synchronized, traveling-wave, clustered, or random phase state."""
        count = len(self.base_complex.nodes)
        if state == "synchronized":
            return np.zeros(count)
        if state == "traveling_wave":
            return np.arange(count) * 2 * np.pi / count
        if state == "clustered":
            return (np.arange(count) % 2) * np.pi
        if state == "random":
            return np.full(count, np.nan)
        raise ValueError("state must be synchronized, traveling_wave, clustered, or random")

    def generate(
        self,
        *,
        steps: int = 500,
        dt: float = 0.02,
        natural_frequencies: ArrayLike | float = 1.0,
        coupling: float = 0.5,
        state: str = "traveling_wave",
        phase_noise: float = 0.0,
        measurement_noise: float = 0.0,
        signal_amplitude: float = 1.0,
        edge_removals: Mapping[int, Iterable[str | Sequence[CellId]]] | None = None,
        face_schedule: Mapping[int, Iterable[str | Sequence[CellId]]] | None = None,
        missing_edges: Mapping[int, Iterable[str | Sequence[CellId]]] | None = None,
        seed: int = 0,
    ) -> AdapterOutput:
        """Integrate a Kuramoto-style network and construct topology snapshots."""
        if steps < 1 or dt <= 0:
            raise ValueError("steps and dt must be positive")
        rng = np.random.default_rng(seed)
        count = len(self.base_complex.nodes)
        frequencies = np.broadcast_to(np.asarray(natural_frequencies, dtype=float), (count,)).copy()
        phases = np.empty((steps, count), dtype=float)
        initial = self.initial_phases(state)
        phases[0] = rng.uniform(-np.pi, np.pi, count) if np.any(np.isnan(initial)) else initial
        node_index = {node_id: index for index, node_id in enumerate(self.base_complex.node_ids)}
        neighbors: list[list[int]] = [[] for _ in range(count)]
        for edge in self.base_complex.edges:
            source, target = node_index[str(edge.source)], node_index[str(edge.target)]
            neighbors[source].append(target)
            neighbors[target].append(source)
        for time_index in range(1, steps):
            previous = phases[time_index - 1]
            derivative = frequencies.copy()
            for oscillator, adjacent in enumerate(neighbors):
                if adjacent:
                    derivative[oscillator] += coupling * np.mean(
                        np.sin(previous[adjacent] - previous[oscillator])
                    )
            process_noise = rng.normal(0.0, phase_noise, count) if phase_noise else 0.0
            phases[time_index] = wrap_phase(previous + dt * derivative + process_noise)

        snapshots: list[ComplexSnapshot] = []
        signals: list[EdgeSignal] = []
        clean_edge_values = np.full((steps, len(self.base_complex.edges)), np.nan)
        base_edge_index = {edge.id: index for index, edge in enumerate(self.base_complex.edges)}
        labels = np.full(steps, state, dtype=object).astype(str)
        for time_index in range(steps):
            removed = list((edge_removals or {}).get(time_index, ()))
            active_edge_ids = [
                edge.id
                for edge in self.base_complex.edges
                if not self._edge_selected(edge.id, edge.key, removed)
            ]
            scheduled_faces = (face_schedule or {}).get(time_index)
            active_face_ids = None
            extra_faces: list[OrientedFace] | None = None
            if scheduled_faces is not None:
                scheduled_list = list(scheduled_faces)
                active_face_ids = [str(value) for value in scheduled_list if isinstance(value, str)]
                extra_faces = [
                    OrientedFace(tuple(value))
                    for value in scheduled_list
                    if not isinstance(value, str)
                ]
            complex_ = self.base_complex.subcomplex(
                active_edges=active_edge_ids,
                active_faces=active_face_ids,
            )
            if extra_faces:
                complex_ = complex_.with_faces(extra_faces)
            unavailable = list((missing_edges or {}).get(time_index, ()))
            observed = np.array(
                [
                    not self._edge_selected(edge.id, edge.key, unavailable)
                    for edge in complex_.edges
                ],
                dtype=bool,
            )
            snapshot = ComplexSnapshot(
                complex_,
                time_index * dt,
                ObservationMask(observed, complex_.edge_ids),
                {"coordination_mode": state, "sequence_index": time_index},
            )
            mapping = {}
            for edge in complex_.edges:
                difference = (
                    phases[time_index, node_index[str(edge.target)]]
                    - phases[time_index, node_index[str(edge.source)]]
                )
                clean_value = signal_amplitude * float(wrap_phase(difference))
                clean_edge_values[time_index, base_edge_index[edge.id]] = clean_value
                value = clean_value
                if measurement_noise:
                    value += float(rng.normal(0.0, measurement_noise))
                mapping[edge.key] = value if observed[len(mapping)] else np.nan
            snapshots.append(snapshot)
            signals.append(EdgeSignal.from_mapping(mapping, {"label": state}))
        sequence = DynamicComplexSequence(snapshots)
        return AdapterOutput(
            sequence,
            signals,
            labels,
            np.arange(steps) * dt,
            {"phases": phases, "clean_edge_values": clean_edge_values},
            {
                "adapter": type(self).__name__,
                "seed": seed,
                "state": state,
                "coupling": coupling,
                "natural_frequencies": frequencies.tolist(),
                "signal_amplitude": signal_amplitude,
                "base_edge_ids": list(self.base_complex.edge_ids),
            },
        )

    @staticmethod
    def _edge_selected(
        edge_id: str,
        key: tuple[str, str],
        selected: Iterable[str | Sequence[CellId]],
    ) -> bool:
        for value in selected:
            if isinstance(value, str) and value == str(edge_id):
                return True
            if not isinstance(value, str):
                pair = (normalize_id(value[0]), normalize_id(value[1]))
                if pair == key or pair == tuple(reversed(key)):
                    return True
        return False

    def metadata(self) -> dict[str, Any]:
        """Return base network metadata."""
        return {
            "name": type(self).__name__,
            "nodes": list(self.base_complex.node_ids),
            "edges": [list(edge.key) for edge in self.base_complex.edges],
            "faces": [list(face.nodes) for face in self.base_complex.faces],
        }
