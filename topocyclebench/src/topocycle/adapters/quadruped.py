"""Four-foot gait adapter built entirely on public core models."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from topocycle.adapters.base import AdapterOutput, DomainAdapter
from topocycle.adapters.oscillators import wrap_phase
from topocycle.models.cells import OrientedFace
from topocycle.models.complex import CellComplex
from topocycle.models.sequence import ComplexSnapshot, DynamicComplexSequence
from topocycle.models.signals import EdgeSignal, ObservationMask

CANONICAL_FEET = ("front-left", "front-right", "rear-left", "rear-right")

GAIT_OFFSETS: dict[str, np.ndarray] = {
    "trot": np.array([0.0, np.pi, np.pi, 0.0]),
    "pace": np.array([0.0, np.pi, 0.0, np.pi]),
    "bound": np.array([0.0, 0.0, np.pi, np.pi]),
    "walk": np.array([0.0, np.pi, 1.5 * np.pi, 0.5 * np.pi]),
}


class QuadrupedGaitAdapter(DomainAdapter):
    """Convert four-foot phases and contacts into a dynamic oriented ``K4`` complex."""

    def __init__(
        self,
        foot_names: Iterable[str] = CANONICAL_FEET,
        *,
        robot_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.foot_names = tuple(map(str, foot_names))
        if len(self.foot_names) != 4 or len(set(self.foot_names)) != 4:
            raise ValueError("QuadrupedGaitAdapter requires four unique foot names")
        self.robot_metadata = dict(robot_metadata or {})
        self.edges = tuple(combinations(self.foot_names, 2))
        self.full_complex = CellComplex(
            self.foot_names,
            self.edges,
            metadata={"domain": "quadruped_gait", "robot": self.robot_metadata},
        )

    def gait_offsets(self, gait: str) -> np.ndarray:
        """Return canonical phase offsets in this adapter's foot order."""
        if gait not in GAIT_OFFSETS:
            raise ValueError(f"Unknown gait {gait!r}; choose {', '.join(GAIT_OFFSETS)}")
        return GAIT_OFFSETS[gait].copy()

    def semantic_generator(self, gait: str) -> np.ndarray:
        """Return the gait's oriented relative-phase edge template."""
        offsets = self.gait_offsets(gait)
        index = {name: i for i, name in enumerate(self.foot_names)}
        return np.array(
            [
                float(wrap_phase(offsets[index[target]] - offsets[index[source]]))
                for source, target in self.edges
            ]
        )[:, None]

    def synthesize_phases(
        self,
        gait: str,
        *,
        steps: int,
        cycles: float = 8.0,
        noise: float = 0.0,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate foot phases and per-sample gait labels."""
        rng = np.random.default_rng(seed)
        base = np.linspace(0.0, cycles * 2 * np.pi, steps, endpoint=False)
        if gait == "trot_to_pace":
            start, finish = GAIT_OFFSETS["trot"], GAIT_OFFSETS["pace"]
            blend = np.linspace(0.0, 1.0, steps)[:, None]
            offsets = (1.0 - blend) * start + blend * finish
            labels = np.where(np.arange(steps) < steps // 2, "trot", "pace")
        else:
            offsets = np.broadcast_to(self.gait_offsets(gait), (steps, 4))
            labels = np.full(steps, gait)
        phases = base[:, None] + offsets
        if noise:
            phases += rng.normal(0.0, noise, phases.shape)
        return wrap_phase(phases), labels.astype(str)

    @staticmethod
    def contacts_from_phases(phases: ArrayLike, duty_factor: float = 0.6) -> np.ndarray:
        """Mark the first ``duty_factor`` of each phase cycle as stance/contact."""
        if not 0 <= duty_factor <= 1:
            raise ValueError("duty_factor must lie in [0, 1]")
        normalized = np.mod(np.asarray(phases, dtype=float), 2 * np.pi) / (2 * np.pi)
        return normalized < duty_factor

    def from_arrays(
        self,
        phases: ArrayLike,
        contacts: ArrayLike | None = None,
        *,
        labels: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
        measurement_noise: float = 0.0,
        mask_contact_edges: bool = False,
        fill_contact_faces: bool = True,
        disabled_feet: Mapping[int, Iterable[str]] | Iterable[str] | None = None,
        unavailable_feet: Mapping[int, Iterable[str]] | Iterable[str] | None = None,
        seed: int = 0,
    ) -> AdapterOutput:
        """Convert phase/contact inputs into signals and contact-dependent snapshots."""
        phase_values = np.asarray(phases, dtype=float)
        if phase_values.ndim != 2 or phase_values.shape[1] != 4:
            raise ValueError("phases must be samples x four feet")
        steps = phase_values.shape[0]
        contact_values = (
            self.contacts_from_phases(phase_values)
            if contacts is None
            else np.asarray(contacts, dtype=bool)
        )
        if contact_values.shape != phase_values.shape:
            raise ValueError("contacts must match phase shape")
        label_values = (
            np.full(steps, "unlabeled", dtype=object).astype(str)
            if labels is None
            else np.asarray(labels, dtype=str).reshape(-1)
        )
        if len(label_values) != steps:
            raise ValueError("labels and phase sample counts differ")
        time_values = (
            np.arange(steps, dtype=float)
            if timestamps is None
            else np.asarray(timestamps, dtype=float).reshape(-1)
        )
        if len(time_values) != steps:
            raise ValueError("timestamps and phase sample counts differ")
        rng = np.random.default_rng(seed)
        foot_index = {name: index for index, name in enumerate(self.foot_names)}
        snapshots: list[ComplexSnapshot] = []
        signals: list[EdgeSignal] = []
        clean_edge_values = np.full((steps, len(self.full_complex.edges)), np.nan)
        full_edge_index = {edge.id: index for index, edge in enumerate(self.full_complex.edges)}
        for time_index in range(steps):
            disabled = self._disabled_at(disabled_feet, time_index)
            unavailable = self._disabled_at(unavailable_feet, time_index)
            unknown_disabled = disabled - set(self.foot_names)
            if unknown_disabled:
                raise ValueError(f"Unknown disabled foot name(s): {sorted(unknown_disabled)}")
            unknown_unavailable = unavailable - set(self.foot_names)
            if unknown_unavailable:
                raise ValueError(f"Unknown unavailable foot name(s): {sorted(unknown_unavailable)}")
            active_nodes = [name for name in self.foot_names if name not in disabled]
            active_complex = self.full_complex.subcomplex(active_nodes=active_nodes)
            faces: list[OrientedFace] = []
            if fill_contact_faces:
                contacting = [
                    name for name in active_nodes if contact_values[time_index, foot_index[name]]
                ]
                for nodes in combinations(contacting, 3):
                    faces.append(OrientedFace(nodes, metadata={"reason": "contact_constraint"}))
            active_complex = active_complex.with_faces(faces)
            observed = np.array(
                [
                    (
                        not mask_contact_edges
                        or not (
                            contact_values[time_index, foot_index[str(edge.source)]]
                            or contact_values[time_index, foot_index[str(edge.target)]]
                        )
                    )
                    and str(edge.source) not in unavailable
                    and str(edge.target) not in unavailable
                    for edge in active_complex.edges
                ],
                dtype=bool,
            )
            mapping: dict[tuple[str, str], float] = {}
            for edge_index, edge in enumerate(active_complex.edges):
                clean_value = float(
                    wrap_phase(
                        phase_values[time_index, foot_index[str(edge.target)]]
                        - phase_values[time_index, foot_index[str(edge.source)]]
                    )
                )
                clean_edge_values[time_index, full_edge_index[edge.id]] = clean_value
                value = clean_value
                if measurement_noise:
                    value += float(rng.normal(0.0, measurement_noise))
                mapping[edge.key] = value if observed[edge_index] else np.nan
            snapshots.append(
                ComplexSnapshot(
                    active_complex,
                    float(time_values[time_index]),
                    ObservationMask(observed, active_complex.edge_ids),
                    {
                        "contacts": {
                            name: bool(contact_values[time_index, foot_index[name]])
                            for name in self.foot_names
                        },
                        "disabled_feet": sorted(disabled),
                        "unavailable_feet": sorted(unavailable),
                        "coordination_mode": str(label_values[time_index]),
                    },
                )
            )
            signals.append(
                EdgeSignal.from_mapping(
                    mapping, {"coordination_mode": str(label_values[time_index])}
                )
            )
        sequence = DynamicComplexSequence(snapshots)
        return AdapterOutput(
            sequence,
            signals,
            label_values,
            time_values,
            {
                "phases": phase_values,
                "contacts": contact_values,
                "clean_edge_values": clean_edge_values,
            },
            {
                "adapter": type(self).__name__,
                "seed": seed,
                "foot_names": list(self.foot_names),
                "robot_metadata": self.robot_metadata,
                "fill_contact_faces": fill_contact_faces,
                "mask_contact_edges": mask_contact_edges,
                "unavailable_feet_configured": unavailable_feet is not None,
                "base_edge_ids": list(self.full_complex.edge_ids),
            },
        )

    def generate(
        self,
        *,
        gait: str = "trot",
        steps: int = 500,
        cycles: float = 8.0,
        phase_noise: float = 0.0,
        measurement_noise: float = 0.0,
        duty_factor: float = 0.6,
        mask_contact_edges: bool = False,
        fill_contact_faces: bool = True,
        disabled_feet: Mapping[int, Iterable[str]] | Iterable[str] | None = None,
        unavailable_feet: Mapping[int, Iterable[str]] | Iterable[str] | None = None,
        seed: int = 0,
    ) -> AdapterOutput:
        """Generate trot, pace, bound, walk, or a trot-to-pace transition."""
        phases, labels = self.synthesize_phases(
            gait, steps=steps, cycles=cycles, noise=phase_noise, seed=seed
        )
        contacts = self.contacts_from_phases(phases, duty_factor)
        return self.from_arrays(
            phases,
            contacts,
            labels=labels,
            timestamps=np.arange(steps, dtype=float),
            measurement_noise=measurement_noise,
            mask_contact_edges=mask_contact_edges,
            fill_contact_faces=fill_contact_faces,
            disabled_feet=disabled_feet,
            unavailable_feet=unavailable_feet,
            seed=seed,
        )

    @staticmethod
    def _disabled_at(
        disabled: Mapping[int, Iterable[str]] | Iterable[str] | None,
        index: int,
    ) -> set[str]:
        if disabled is None:
            return set()
        if isinstance(disabled, Mapping):
            return set(map(str, disabled.get(index, ())))
        return set(map(str, disabled))

    def metadata(self) -> dict[str, Any]:
        """Return adapter naming and robot metadata."""
        return {
            "name": type(self).__name__,
            "foot_names": list(self.foot_names),
            "canonical_feet": list(CANONICAL_FEET),
            "robot_metadata": dict(self.robot_metadata),
            "supported_gaits": [*GAIT_OFFSETS, "trot_to_pace"],
        }
