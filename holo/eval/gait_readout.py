# Read a gait coordinate off a physical rollout and compare the contact-adaptive
# reader against fixed baselines.
#
# A rollout gives foot contacts, not generator amplitudes, so the readout chain is
# contacts -> per-leg phase -> edge signal -> gait coordinate.
#
# The readers form a two-by-two so that a difference can be attributed. One axis is
# the subspace (harmonic-only versus the gait subspace); the other is contact
# adaptivity (fit only the readable edges versus a fixed basis):
#
#                    | harmonic subspace  | gait subspace
#   contact-adaptive | HarmonicOnly       | ContactAdaptiveGait
#   fixed            |  (none)            | LeastSquares
#
# ThreeEdge is a weaker fixed-pair readout. Comparing ContactAdaptiveGait with
# LeastSquares isolates contact adaptivity; comparing it with HarmonicOnly isolates
# the subspace.
#
# Every reader receives the same six edge values and the same contact trace. The
# adaptive readers use the contact structure to decide which values are
# meaningless; the fixed readers do not.
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from holo.morphology.cell_complex import FOOT_NAMES, FULL_FOOT_EDGES
from holo.morphology.gait_homology import (
    GAIT_NAMES,
    PAIR_FAMILIES,
    PURE_GAIT_NAMES,
    contact_complex,
    gait_coherence_patterns,
    gait_design_matrix,
    gait_generator_flows,
    gait_plane,
    gait_plane_directions,
    identifiability,
    observed_edge_mask,
)
from holo.morphology.homology import harmonic_projector, matrix_rank


MINIMUM_CYCLES_FOR_PHASE = 1.0


@dataclass(frozen=True)
class GaitReadout:
    """One reader's answer on one window."""

    reader: str
    names: tuple[str, ...]
    coordinates: np.ndarray
    prediction: str
    confidence: float
    identifiable_rank: int
    observed_edges: int
    beta1: int

    def to_dict(self) -> dict[str, object]:
        return {
            "reader": self.reader,
            "names": list(self.names),
            "coordinates": [float(value) for value in self.coordinates],
            "prediction": self.prediction,
            "confidence": float(self.confidence),
            "identifiable_rank": int(self.identifiable_rank),
            "observed_edges": int(self.observed_edges),
            "beta1": int(self.beta1),
        }


@dataclass(frozen=True)
class LegPhases:
    """Per-leg gait phase estimated over one window, plus what was readable."""

    phases: dict[str, float]
    silent_feet: tuple[str, ...]
    stance_feet: tuple[str, ...]
    duty_factors: dict[str, float]
    cycles: dict[str, float]
    dominant_period_steps: float


def _wrap(angle: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


# A coordinate whose gait-plane component is this small relative to its length has
# essentially no pairing structure: every foot pair is behaving the same way. That
# is a pronk (or a stand), which is the origin of the gait plane by construction.
PRONK_PLANE_FRACTION = 0.20


def classify_gait(coordinates: np.ndarray, names: Sequence[str] = GAIT_NAMES) -> str:
    """Name the gait a coordinate denotes, on the gait plane.

    Classification happens after the duty-factor axis is projected out
    (:func:`holo.morphology.gait_homology.gait_plane`), so a correct gait held at
    any stance duration is still that gait, and a robot with no leg pairing at all
    is a pronk rather than being forced into the nearest two-beat label.

    Every reader in the comparison is scored through this function, so readers
    cannot differ by decision rule.
    """
    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.shape != (len(names),):
        raise ValueError(f"expected {len(names)} coordinates, got {coordinates.shape}")
    norm = float(np.linalg.norm(coordinates))
    if norm <= 1e-9:
        return "undetermined"
    projected = gait_plane(coordinates)
    if float(np.linalg.norm(projected)) <= PRONK_PLANE_FRACTION * norm:
        return "pronk"
    directions = gait_plane_directions()
    return max(
        directions,
        key=lambda gait: float(projected @ directions[gait]),
    )


def classify_gait_naive(coordinates: np.ndarray) -> str:
    """Nearest pure-gait prototype by cosine on the raw coordinate (biased).

    Kept only so its bias can be measured. There is no duty-factor projection: a
    gait with duty factor above 0.5 has double-support phases in which every foot
    pair agrees, so its raw coordinate drifts toward pronk, and readers are
    rewarded or penalized depending on whether their error points the same way.
    Under a dropped leg this rule gives a spurious advantage to the
    contact-adaptive reader over the fixed least-squares baseline.
    ``DECISION_RULES`` exposes both rules so they can be compared side by side.
    """
    coordinates = np.asarray(coordinates, dtype=float)
    norm = float(np.linalg.norm(coordinates))
    if norm <= 1e-9:
        return "undetermined"
    prototypes = pure_gait_coordinates()
    direction = coordinates / norm
    return max(
        prototypes,
        key=lambda gait: float(
            direction @ (prototypes[gait] / np.linalg.norm(prototypes[gait]))
        ),
    )


DECISION_RULES = {
    "gait_plane": classify_gait,
    "naive": classify_gait_naive,
}


def pure_gait_coordinates() -> dict[str, np.ndarray]:
    """Coordinates of each pure gait in the gait subspace."""
    design = gait_design_matrix()
    patterns = gait_coherence_patterns()
    return {
        gait: np.linalg.lstsq(design, patterns[gait], rcond=None)[0]
        for gait in PURE_GAIT_NAMES
    }


def gait_confidence(coordinates: np.ndarray) -> float:
    """Cosine margin between the best and the runner-up gait, in [0, 1].

    Zero means the reading sits on a decision boundary; one means it lands on a
    pure gait and nothing else is close.
    """
    coordinates = np.asarray(coordinates, dtype=float)
    norm = float(np.linalg.norm(coordinates))
    if norm <= 1e-9:
        return 0.0
    projected = gait_plane(coordinates)
    plane_norm = float(np.linalg.norm(projected))
    if plane_norm <= PRONK_PLANE_FRACTION * norm:
        # A pronk's confidence is how completely the pairing structure is absent.
        return float(np.clip(1.0 - plane_norm / (PRONK_PLANE_FRACTION * norm), 0.0, 1.0))
    direction = projected / plane_norm
    scores = sorted(
        float(direction @ vector) for vector in gait_plane_directions().values()
    )
    return float(np.clip(scores[-1] - scores[-2], 0.0, 1.0))


def coherence_edge_signal(phases: dict[str, float]) -> np.ndarray:
    """Phase-coherence signal cos(phi_j - phi_i) on the six foot-pair edges.

    Trot, pace and bound differ in which legs are in phase, which is a symmetric
    relation, so gait is read from this signal rather than from a circulation.
    """
    return np.asarray(
        [
            float(np.cos(phases[target] - phases[source]))
            for source, target in FULL_FOOT_EDGES
        ],
        dtype=float,
    )


def circulation_edge_signal(phases: dict[str, float]) -> np.ndarray:
    """Antisymmetric phase-lead flow sin(phi_j - phi_i), for reference only.

    This is an edge flow, but it vanishes for every two-beat gait (in-phase and
    antiphase legs both give zero), so gait is not read from it.
    """
    return np.asarray(
        [
            float(np.sin(phases[target] - phases[source]))
            for source, target in FULL_FOOT_EDGES
        ],
        dtype=float,
    )


def leg_phases_from_contacts(
    contacts: dict[str, Sequence[float]] | np.ndarray,
    *,
    minimum_cycles: float = MINIMUM_CYCLES_FOR_PHASE,
    stance_fraction_for_planted: float = 0.98,
) -> LegPhases:
    """Estimate each leg's gait phase from its binary contact trace.

    The contact signal of a walking leg is a square wave at the gait frequency.
    Its analytic signal gives a phase; the mean phase over the window, referred to
    a common carrier, gives the leg's position in the gait cycle. A leg that never
    lifts or never lands has no cycle in this window, so its phase is undefined
    and it is reported as silent. Silent feet are the dropped-signal case that the
    contact-adaptive reader handles.
    """
    matrix = _contact_matrix(contacts)
    steps = matrix.shape[0]
    if steps < 8:
        raise ValueError("need at least eight control steps to estimate a gait phase")

    dominant_period = _dominant_period_steps(matrix)
    cycles = {}
    duty = {}
    phases = {}
    silent: list[str] = []
    stance: list[str] = []
    for index, foot in enumerate(FOOT_NAMES):
        signal = matrix[:, index]
        duty[foot] = float(np.mean(signal))
        transitions = int(np.sum(np.abs(np.diff(signal)) > 0.5))
        cycles[foot] = transitions / 2.0
        centered = signal - np.mean(signal)
        if (
            cycles[foot] < minimum_cycles
            or float(np.linalg.norm(centered)) <= 1e-9
        ):
            silent.append(foot)
            phases[foot] = 0.0
            if duty[foot] >= stance_fraction_for_planted:
                stance.append(foot)
            continue
        phases[foot] = _analytic_phase(centered, dominant_period)

    reference = _reference_phase(phases, silent)
    phases = {
        foot: float(_wrap(value - reference)) if foot not in silent else 0.0
        for foot, value in phases.items()
    }
    return LegPhases(
        phases=phases,
        silent_feet=tuple(silent),
        stance_feet=tuple(stance),
        duty_factors=duty,
        cycles=cycles,
        dominant_period_steps=dominant_period,
    )


def _contact_matrix(contacts) -> np.ndarray:
    if isinstance(contacts, dict):
        keys = [f"contact_{foot}" for foot in FOOT_NAMES]
        if all(key in contacts for key in keys):
            columns = [np.asarray(contacts[key], dtype=float) for key in keys]
        else:
            columns = [np.asarray(contacts[foot], dtype=float) for foot in FOOT_NAMES]
        matrix = np.column_stack(columns)
    else:
        matrix = np.asarray(contacts, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(FOOT_NAMES):
        raise ValueError(
            f"expected a (steps, {len(FOOT_NAMES)}) contact matrix in FL/FR/RL/RR "
            f"order, received shape {matrix.shape}"
        )
    return (matrix > 0.5).astype(float)


def _dominant_period_steps(matrix: np.ndarray) -> float:
    """Shared gait period, from the strongest common spectral line of all feet."""
    steps = matrix.shape[0]
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    power = np.sum(np.abs(np.fft.rfft(centered, axis=0)) ** 2, axis=1)
    power[0] = 0.0
    peak = int(np.argmax(power))
    if peak == 0:
        return float(steps)
    return float(steps / peak)


def _analytic_phase(centered: np.ndarray, dominant_period: float) -> float:
    """Phase of a leg's contact oscillation at the shared gait frequency.

    A single Fourier coefficient at the shared carrier is used rather than a full
    Hilbert transform: the carrier is common to all four legs by construction, so
    the coefficients are directly comparable and one noisy leg cannot drag the
    others onto a different frequency.
    """
    steps = centered.shape[0]
    times = np.arange(steps, dtype=float)
    carrier = np.exp(-2j * np.pi * times / max(dominant_period, 2.0))
    coefficient = complex(np.sum(centered * carrier))
    if abs(coefficient) <= 1e-12:
        return 0.0
    return float(np.angle(coefficient))


def _reference_phase(phases: dict[str, float], silent: Sequence[str]) -> float:
    """Refer all legs to a common origin, so a global phase shift is not a gait."""
    readable = [phases[foot] for foot in FOOT_NAMES if foot not in silent]
    if not readable:
        return 0.0
    return float(np.angle(np.mean(np.exp(1j * np.asarray(readable)))))


class _BaseGaitReader:
    name = "base"

    def read(
        self,
        signal: np.ndarray,
        *,
        silent_feet: Sequence[str] = (),
        stance_feet: Sequence[str] = (),
    ) -> GaitReadout:
        raise NotImplementedError

    def read_contacts(
        self, contacts, *, minimum_cycles: float = MINIMUM_CYCLES_FOR_PHASE
    ) -> GaitReadout:
        estimate = leg_phases_from_contacts(contacts, minimum_cycles=minimum_cycles)
        return self.read(
            coherence_edge_signal(estimate.phases),
            silent_feet=estimate.silent_feet,
            stance_feet=estimate.stance_feet,
        )

    @staticmethod
    def _solve(design: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, int]:
        rank = matrix_rank(design)
        if rank == 0 or design.size == 0:
            return np.zeros(design.shape[1], dtype=float), 0
        coordinates, *_ = np.linalg.lstsq(design, values, rcond=None)
        return coordinates, rank


class ContactAdaptiveGaitReader(_BaseGaitReader):
    """Gait-subspace reader that drops edges of silent feet before fitting.

    The returned coordinate is a least-squares fit on the readable-edge subset;
    it does not use support-face filling, the contact complex, or ``beta1`` to
    re-base that coordinate. Those quantities are reported through
    :func:`identifiability` only. This is missing-data handling, not a
    topological re-basing. The direction-based classification metric is
    insensitive to the resulting change in coordinate scale.
    """

    name = "contact_adaptive_gait"

    def read(
        self,
        signal: np.ndarray,
        *,
        silent_feet: Sequence[str] = (),
        stance_feet: Sequence[str] = (),
    ) -> GaitReadout:
        values = np.asarray(signal, dtype=float)
        mask = observed_edge_mask(silent_feet)
        coordinates, rank = self._solve(gait_design_matrix()[mask], values[mask])
        report = identifiability(silent_feet, stance_feet)
        return GaitReadout(
            reader=self.name,
            names=GAIT_NAMES,
            coordinates=coordinates,
            prediction=classify_gait(coordinates) if rank else "undetermined",
            confidence=gait_confidence(coordinates) if rank else 0.0,
            identifiable_rank=rank,
            observed_edges=report.observed_edges,
            beta1=report.beta1,
        )


class HarmonicOnlyGaitReader(_BaseGaitReader):
    """Project onto ker(L1) and read generator amplitudes.

    Kept as a comparison. It is rank-deficient on physical gait signals, so do not
    use it as the gait descriptor.
    """

    name = "harmonic_only"

    def read(
        self,
        signal: np.ndarray,
        *,
        silent_feet: Sequence[str] = (),
        stance_feet: Sequence[str] = (),
    ) -> GaitReadout:
        values = np.asarray(signal, dtype=float)
        mask = observed_edge_mask(silent_feet)
        complex_ = contact_complex(stance_feet)
        flows = np.column_stack([gait_generator_flows()[name] for name in GAIT_NAMES])
        projected = harmonic_projector(complex_) @ flows
        coordinates, rank = self._solve(projected[mask], values[mask])
        report = identifiability(silent_feet, stance_feet)
        return GaitReadout(
            reader=self.name,
            names=GAIT_NAMES,
            coordinates=coordinates,
            prediction=classify_gait(coordinates) if rank else "undetermined",
            confidence=gait_confidence(coordinates) if rank else 0.0,
            identifiable_rank=rank,
            observed_edges=report.observed_edges,
            beta1=report.beta1,
        )


class LeastSquaresGaitReader(_BaseGaitReader):
    """Fixed baseline: full-K4 least squares with no contact adaptation.

    A least-squares estimator on the full foot graph without contact-adaptive
    filling. It consumes all six edges as given, including the edges of a leg
    whose phase is undefined, and cannot tell that those values are meaningless.

    It denoises by over-determination, so it is expected to do well on clean and
    additive-noise inputs. It sees the same six values and contact trace as the
    adaptive reader but does not use the contact structure.
    """

    name = "fixed_least_squares"

    def read(
        self,
        signal: np.ndarray,
        *,
        silent_feet: Sequence[str] = (),
        stance_feet: Sequence[str] = (),
    ) -> GaitReadout:
        values = np.asarray(signal, dtype=float)
        coordinates, rank = self._solve(gait_design_matrix(), values)
        return GaitReadout(
            reader=self.name,
            names=GAIT_NAMES,
            coordinates=coordinates,
            prediction=classify_gait(coordinates) if rank else "undetermined",
            confidence=gait_confidence(coordinates) if rank else 0.0,
            identifiable_rank=rank,
            observed_edges=len(FULL_FOOT_EDGES),
            beta1=3,
        )


class ThreeEdgeGaitReader(_BaseGaitReader):
    """The weak baseline: read each gait off its own two synchronized foot pairs.

    Like the least-squares baseline it is fixed: it always reads the same edges
    and cannot tell that a leg's phase is undefined.
    """

    name = "fixed_pair_readout"

    def read(
        self,
        signal: np.ndarray,
        *,
        silent_feet: Sequence[str] = (),
        stance_feet: Sequence[str] = (),
    ) -> GaitReadout:
        values = np.asarray(signal, dtype=float)
        index = {edge: position for position, edge in enumerate(FULL_FOOT_EDGES)}
        coordinates = np.asarray(
            [
                float(
                    np.mean(
                        [values[index[_ordered(pair)]] for pair in PAIR_FAMILIES[gait]]
                    )
                )
                for gait in GAIT_NAMES
            ],
            dtype=float,
        )
        return GaitReadout(
            reader=self.name,
            names=GAIT_NAMES,
            coordinates=coordinates,
            prediction=classify_gait(coordinates),
            confidence=gait_confidence(coordinates),
            identifiable_rank=len(GAIT_NAMES),
            observed_edges=len(FULL_FOOT_EDGES),
            beta1=3,
        )


def _ordered(pair: tuple[str, str]) -> tuple[str, str]:
    return pair if pair in FULL_FOOT_EDGES else (pair[1], pair[0])


def all_readers() -> tuple[_BaseGaitReader, ...]:
    """The four readers in the comparison, contact-adaptive reader first."""
    return (
        ContactAdaptiveGaitReader(),
        HarmonicOnlyGaitReader(),
        LeastSquaresGaitReader(),
        ThreeEdgeGaitReader(),
    )


@dataclass(frozen=True)
class GaitTraceWindow:
    start_step: int
    end_step: int
    coordinates: np.ndarray
    prediction: str
    confidence: float
    harmonic_energy: float
    stance_fraction: float
    silent_feet: tuple[str, ...]
    identifiable_rank: int
    beta1: int


def windowed_gait_trace(
    contacts,
    *,
    window_steps: int = 80,
    stride_steps: int = 20,
    reader: _BaseGaitReader | None = None,
) -> list[GaitTraceWindow]:
    """Slide the reader along a rollout to get a gait coordinate over time.

    Each window also records harmonic energy, so the output gives
    harmonic-energy-versus-gait traces for trained policies and makes a commanded
    gait transition measurable.
    """
    matrix = _contact_matrix(contacts)
    reader = reader or ContactAdaptiveGaitReader()
    complex_projector = harmonic_projector(contact_complex(()))
    windows: list[GaitTraceWindow] = []
    steps = matrix.shape[0]
    if steps < window_steps:
        raise ValueError(
            f"rollout has {steps} steps, shorter than the {window_steps}-step window"
        )
    for start in range(0, steps - window_steps + 1, max(1, stride_steps)):
        chunk = matrix[start : start + window_steps]
        estimate = leg_phases_from_contacts(chunk)
        signal = coherence_edge_signal(estimate.phases)
        readout = reader.read(
            signal,
            silent_feet=estimate.silent_feet,
            stance_feet=estimate.stance_feet,
        )
        harmonic = complex_projector @ signal
        windows.append(
            GaitTraceWindow(
                start_step=start,
                end_step=start + window_steps,
                coordinates=readout.coordinates,
                prediction=readout.prediction,
                confidence=readout.confidence,
                harmonic_energy=float(harmonic @ harmonic),
                stance_fraction=float(np.mean(chunk)),
                silent_feet=estimate.silent_feet,
                identifiable_rank=readout.identifiable_rank,
                beta1=readout.beta1,
            )
        )
    return windows


def rollout_gait_coordinate(contacts) -> GaitReadout:
    """One gait coordinate for a whole rollout, using the contact-adaptive reader."""
    return ContactAdaptiveGaitReader().read_contacts(contacts)


__all__ = [
    "ContactAdaptiveGaitReader",
    "GaitReadout",
    "GaitTraceWindow",
    "HarmonicOnlyGaitReader",
    "LeastSquaresGaitReader",
    "LegPhases",
    "ThreeEdgeGaitReader",
    "all_readers",
    "circulation_edge_signal",
    "classify_gait",
    "coherence_edge_signal",
    "gait_confidence",
    "leg_phases_from_contacts",
    "pure_gait_coordinates",
    "rollout_gait_coordinate",
    "windowed_gait_trace",
]
