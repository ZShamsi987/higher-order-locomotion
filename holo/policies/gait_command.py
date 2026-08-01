"""Gait coordinate as a control interface.

The three-dimensional coordinate that :mod:`holo.eval.gait_readout` extracts from a
rollout is used here to command a gait; sweeping it between two pure gaits drives a
transition. Unlike the CPG baseline (``holo/policies/cpg_baseline.py``) there is no
phase clock, frequency, or reference trajectory, and no robot parameter is read, so
the command algebra is morphology-independent (physical execution still depends on
each body's joint kinematics, e.g. ANYmal-C's hind knees). The online reward uses
:func:`instantaneous_gait_coordinate`, which applies the same linear map to the
per-step contact-agreement vector, so no phase has to be estimated.
"""

# The command, the reward target, and the readout share one coordinate system.

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from holo.morphology.cell_complex import FOOT_NAMES, FULL_FOOT_EDGES
from holo.morphology.gait_homology import (
    GAIT_NAMES,
    LEG_PHASE_PATTERNS,
    PURE_GAIT_NAMES,
    coherence_pattern,
    gait_design_matrix,
    gait_plane,
)


# The gait signal is binary foot-contact agreement, not cosine phase coherence. At
# 50% duty this is the time-averaged agreement of two square contact waves
# separated by phase ``delta``, a triangular function of ``delta``.
GAIT_SIGNAL_CONTRACT = "binary-contact-agreement-triangular-v1"
GAIT_MATCH_SCALE = 1.5
GAIT_COORDINATE_MATCH_FORMULA = (
    "exp(-scale * (1 - cosine(gait_plane_pairing_direction))) with nonzero directions only"
)
GAIT_ACTIVITY_REFERENCE_STEPS = 128
GAIT_MINIMUM_TRANSITIONS_PER_FOOT = 2
GAIT_MAXIMUM_TRANSITIONS_PER_FOOT = 24


def temporal_gait_reward(
    contact_history: Sequence[Sequence[float]] | np.ndarray,
    command: GaitCommand | np.ndarray,
    *,
    scale: float = GAIT_MATCH_SCALE,
    minimum_transitions_per_foot: int = GAIT_MINIMUM_TRANSITIONS_PER_FOOT,
    maximum_transitions_per_foot: int = GAIT_MAXIMUM_TRANSITIONS_PER_FOOT,
) -> float:
    """Causal-window gait reward that rejects static contact partitions.

    A one-frame pairing score cannot distinguish a stationary diagonal support
    from a trot. This score requires every foot to visit stance and swing and to
    cross the contact boundary repeatedly, then compares the window's measured
    contact coherence with the command. It takes contact history as input, so
    no phase clock is added to the policy observation.
    """
    return float(
        temporal_gait_components(
            contact_history,
            command,
            scale=scale,
            minimum_transitions_per_foot=minimum_transitions_per_foot,
            maximum_transitions_per_foot=maximum_transitions_per_foot,
        )["reward"]
    )


def temporal_gait_components(
    contact_history: Sequence[Sequence[float]] | np.ndarray,
    command: GaitCommand | np.ndarray,
    *,
    scale: float = GAIT_MATCH_SCALE,
    minimum_transitions_per_foot: int = GAIT_MINIMUM_TRANSITIONS_PER_FOOT,
    maximum_transitions_per_foot: int = GAIT_MAXIMUM_TRANSITIONS_PER_FOOT,
) -> dict[str, float | np.ndarray]:
    """Windowed gait objective and its intermediate values.

    CPU reference for :func:`holo.sim.mjx_velocity_env.temporal_gait_components_jax`.
    The executed coordinate is the mean of the same instantaneous six-edge
    contact-agreement coordinates used online. No separate phase estimator is
    involved, so training, evaluation, and diagnostics all measure one objective.
    """
    history = np.asarray(contact_history, dtype=float)
    if history.ndim != 2 or history.shape[1] != len(FOOT_NAMES) or history.shape[0] < 8:
        raise ValueError("contact history must be at least eight by four")
    binary = history > 0.5
    duty = np.mean(binary, axis=0)
    transitions = np.sum(binary[1:] != binary[:-1], axis=0)
    # Both states must occur and every leg must actually cycle. This drives all
    # static supports, permanent all-contact/all-air, and one-leg dragging to 0.
    coverage = np.minimum(duty, 1.0 - duty) * 2.0
    if maximum_transitions_per_foot < minimum_transitions_per_foot:
        raise ValueError("maximum transitions must not be below the minimum")
    enough_transitions = np.minimum(
        transitions / float(minimum_transitions_per_foot), 1.0
    )
    # Contact chatter could otherwise satisfy the minimum-transition test. The
    # 128-step reference window (2.56 s at 50 Hz) covers two crossings at the
    # slowest (1 Hz) CPG frequency. Only the upper chatter bound scales with
    # window length.
    scaled_maximum = int(
        np.ceil(maximum_transitions_per_foot * history.shape[0] / GAIT_ACTIVITY_REFERENCE_STEPS)
    )
    chatter_penalty = np.clip(
        (scaled_maximum + 1 - transitions), 0.0, 1.0
    )
    # Activity is an eligibility gate, not a frequency/duty reward target.
    # Once every foot is observed cycling without chatter, coordinate quality is
    # measured solely by contact agreement.
    cycling = float(np.all(coverage > 0.0) and np.all(enough_transitions >= 1.0) and np.all(chatter_penalty >= 1.0))
    agreements = np.stack(
        [contact_agreement_signal(row) for row in binary.astype(float)], axis=0
    )
    executed = np.mean(agreements @ gait_coordinate_solver().T, axis=0)
    reward = float(cycling * coordinate_match_score(command, executed, scale=scale))
    target = gait_plane(_target_coordinates(command))
    actual = gait_plane(executed)
    denominator = float(np.linalg.norm(target) * np.linalg.norm(actual))
    # 1-cos(theta) is bounded by 2, so an undefined direction (the gait-plane
    # origin) is reported as the finite worst case rather than +inf. Diagnostics
    # must stay finite to be written into checkpoint summaries; the reward is
    # unaffected because ``cycling`` still gates it.
    coordinate_error = (
        float(1.0 - np.clip((target @ actual) / denominator, -1.0, 1.0))
        if denominator > 1e-9 else 2.0
    )
    return {
        "reward": reward,
        "coordinate_error": coordinate_error,
        "cycling_score": cycling,
        "executed_coordinates": executed,
        "duty": duty,
        "transitions": transitions.astype(float),
    }


# ``pronk`` remains a valid readout label, but its projected pairing direction is
# the gait-plane origin. The pair-direction reward has nothing to match for it, so
# it is excluded from gait-command training.
CONTROLLED_GAITS: tuple[str, ...] = ("trot", "pace", "bound")
HEADLINE_GAITS: tuple[str, ...] = ("trot", "pace")
COMMANDABLE_GAITS: tuple[str, ...] = CONTROLLED_GAITS


def gait_coordinate_solver() -> np.ndarray:
    """The fixed 3x6 map from an edge-coherence vector to a gait coordinate.

    One matrix serves the offline reader, the online reward, and the command
    encoder, so commanded and executed coordinates are directly comparable.
    """
    return np.linalg.pinv(gait_design_matrix())


def coordinates_of(gait: str) -> np.ndarray:
    """Gait-subspace coordinate of a pure gait."""
    return gait_coordinate_solver() @ coherence_pattern(gait)


@dataclass(frozen=True)
class GaitCommand:
    """A commanded point in the gait subspace, with the leg phases it denotes."""

    leg_phases: tuple[float, ...]
    label: str

    def __post_init__(self) -> None:
        if len(self.leg_phases) != len(FOOT_NAMES):
            raise ValueError(
                f"expected {len(FOOT_NAMES)} leg phases in FL/FR/RL/RR order"
            )

    @property
    def phases(self) -> dict[str, float]:
        return dict(zip(FOOT_NAMES, self.leg_phases, strict=True))

    @property
    def contact_agreement_target(self) -> np.ndarray:
        """Expected binary-contact agreement for the command's leg phases.

        This differs from cosine phase coherence away from the pure 0/pi
        pairings. The same signal is used by the command, online reward,
        evaluator, transition scorer, and CPG comparison. The target represents
        the commanded pairing at a 50% duty reference; projecting its coordinate
        onto the gait plane removes duty-axis shifts but not duty-dependent
        magnitude.
        """
        phases = self.phases
        return np.asarray(
            [
                float(
                    1.0
                    - 2.0
                    * abs((phases[target] - phases[source] + np.pi) % (2.0 * np.pi) - np.pi)
                    / np.pi
                )
                for source, target in FULL_FOOT_EDGES
            ],
            dtype=float,
        )

    @property
    def coherence_target(self) -> np.ndarray:
        """Compatibility alias for the gait contact-agreement target."""
        return self.contact_agreement_target

    @property
    def coordinates(self) -> np.ndarray:
        """The commanded gait coordinate, which the reader should report back."""
        return gait_coordinate_solver() @ self.contact_agreement_target

    @property
    def pairing_target(self) -> np.ndarray:
        """The reward target handed to the environment, in the same space and units."""
        return self.coordinates

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "leg_phases": [float(value) for value in self.leg_phases],
            "coordinates": [float(value) for value in self.coordinates],
            "coordinate_names": list(GAIT_NAMES),
            "signal_contract": GAIT_SIGNAL_CONTRACT,
        }


def command_from_gait(gait: str) -> GaitCommand:
    """Command one of the four pure gaits."""
    try:
        pattern = LEG_PHASE_PATTERNS[gait]
    except KeyError as exc:
        raise ValueError(
            f"unknown gait {gait!r}; commandable: {COMMANDABLE_GAITS}"
        ) from exc
    return GaitCommand(
        leg_phases=tuple(float(pattern[foot]) for foot in FOOT_NAMES),
        label=gait,
    )


def interpolate_command(source: str, target: str, blend: float) -> GaitCommand:
    """Sweep the coordinate along a path between two pure gaits.

    Interpolation runs in the leg-phase representation along the shortest arc, so
    the path is continuous on the circle and every intermediate point is a
    physically realizable phase pattern rather than an average of two contact
    patterns. ``blend=0`` is ``source``; ``blend=1`` is ``target``.
    """
    if not 0.0 <= float(blend) <= 1.0:
        raise ValueError("blend must lie in [0, 1]")
    start = LEG_PHASE_PATTERNS[source]
    end = LEG_PHASE_PATTERNS[target]
    phases = []
    for foot in FOOT_NAMES:
        difference = (end[foot] - start[foot] + np.pi) % (2.0 * np.pi) - np.pi
        phases.append(float((start[foot] + blend * difference) % (2.0 * np.pi)))
    label = source if blend <= 0.0 else target if blend >= 1.0 else f"{source}->{target}@{blend:.2f}"
    return GaitCommand(leg_phases=tuple(phases), label=label)


def transition_schedule(
    source: str,
    target: str,
    steps: int,
    *,
    hold_fraction: float = 0.25,
) -> list[GaitCommand]:
    """Hold source, sweep, then hold target: a commanded gait transition.

    The holds exist so that transition smoothness is measured against a settled
    gait on each side rather than against the sweep's own transient.
    """
    if steps < 3:
        raise ValueError("a transition needs at least three steps")
    if not 0.0 <= hold_fraction < 0.5:
        raise ValueError("hold_fraction must lie in [0, 0.5)")
    hold = int(round(hold_fraction * steps))
    sweep = max(1, steps - 2 * hold)
    schedule = [command_from_gait(source)] * hold
    for index in range(sweep):
        blend = index / max(sweep - 1, 1)
        schedule.append(interpolate_command(source, target, blend))
    schedule.extend([command_from_gait(target)] * (steps - len(schedule)))
    return schedule[:steps]


def contact_agreement_signal(contacts: Sequence[float] | np.ndarray) -> np.ndarray:
    """Instantaneous edge signal: +1 where two feet share a contact state, -1 else.

    This is the online stand-in for the phase-coherence signal. At any instant of
    a pure two-beat gait it equals that gait's coherence pattern (in a trot the
    diagonal feet always share a state and the lateral feet never do), so no
    phase estimate, history, or clock is needed to reward a gait.
    """
    values = np.asarray(contacts, dtype=float).reshape(-1)
    if values.shape != (len(FOOT_NAMES),):
        raise ValueError(
            f"expected {len(FOOT_NAMES)} contact flags in FL/FR/RL/RR order"
        )
    binary = (values > 0.5).astype(float)
    index = {foot: position for position, foot in enumerate(FOOT_NAMES)}
    return np.asarray(
        [
            1.0 - 2.0 * abs(binary[index[source]] - binary[index[target]])
            for source, target in FULL_FOOT_EDGES
        ],
        dtype=float,
    )


def instantaneous_gait_coordinate(
    contacts: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Read a gait coordinate from one contact vector, with no history."""
    return gait_coordinate_solver() @ contact_agreement_signal(contacts)


def _target_coordinates(command: GaitCommand | np.ndarray) -> np.ndarray:
    return (
        command.coordinates
        if isinstance(command, GaitCommand)
        else np.asarray(command, dtype=float)
    )


def coordinate_match_score(
    command: GaitCommand | np.ndarray,
    executed: np.ndarray,
    *,
    scale: float = GAIT_MATCH_SCALE,
) -> float:
    """Duty-invariant pairing-direction match with an explicit origin gate."""
    if scale < 0.0 or not np.isfinite(scale):
        raise ValueError("gait match scale must be finite and non-negative")
    target = gait_plane(_target_coordinates(command))
    actual = gait_plane(np.asarray(executed, dtype=float))
    if target.shape != actual.shape or target.shape != (len(GAIT_NAMES),):
        raise ValueError(
            f"gait coordinates must both have shape {(len(GAIT_NAMES),)}"
        )
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(actual)):
        raise ValueError("gait coordinates must be finite")
    target_norm = float(np.linalg.norm(target))
    actual_norm = float(np.linalg.norm(actual))
    if target_norm <= 1e-9 or actual_norm <= 1e-9:
        # Standing/pronk has no pairing direction and earns no gait reward.
        return 0.0
    cosine = float(np.clip((target @ actual) / (target_norm * actual_norm), -1.0, 1.0))
    if cosine <= 0.0:
        return 0.0
    return float(np.exp(-scale * (1.0 - cosine)))


def gait_match_reward(
    contacts: Sequence[float] | np.ndarray,
    command: GaitCommand | np.ndarray,
    *,
    scale: float = GAIT_MATCH_SCALE,
) -> float:
    """The environment's per-step gait reward in NumPy, for checking the JAX copy.

    Both coordinates are compared by their nonzero gait-plane direction, so
    correct pairings receive the same reward across supported duty factors.
    ``MJXVelocityTrackingEnv._gait_components`` implements it identically, and
    ``tests/test_gait_command.py`` checks that the two agree.
    """
    return coordinate_match_score(
        command, instantaneous_gait_coordinate(contacts), scale=scale
    )


def match_score(
    command: GaitCommand | np.ndarray,
    executed: np.ndarray,
    *,
    scale: float = GAIT_MATCH_SCALE,
) -> float:
    """Backward-compatible name for the normative coordinate-quality score."""
    return coordinate_match_score(command, executed, scale=scale)


def cpg_phase_offsets(command: GaitCommand) -> dict[str, float]:
    """The leg phase offsets a CPG would need to realize the same command.

    A CPG can also command a gait; the comparison is what each interface costs on
    a second body. This lets the CPG be driven from the same command, so the
    difference is that the CPG also needs a per-body amplitude and frequency.
    """
    return {leg: float(phase) for leg, phase in command.phases.items()}


def assert_morphology_independent(command: GaitCommand) -> None:
    """Check the phase-only construction behind morphology independence.

    This module admits no robot parameter; reconstruction from the canonical
    leg phases therefore verifies the checkable part of that construction.
    """
    coordinates = command.coordinates
    if coordinates.shape != (len(GAIT_NAMES),):
        raise AssertionError("a gait command must be a point in the gait subspace")
    if not np.all(np.isfinite(coordinates)):
        raise AssertionError("gait command coordinates must be finite")
    rebuilt = GaitCommand(leg_phases=command.leg_phases, label=command.label)
    if not np.allclose(rebuilt.coordinates, coordinates, atol=1e-12):
        raise AssertionError("gait command is not determined by its leg phases")


def command_table() -> dict[str, dict[str, object]]:
    """Every commandable gait with its coordinate, for reports and manifests."""
    return {gait: command_from_gait(gait).to_dict() for gait in COMMANDABLE_GAITS}


def parse_command(value: str | Mapping[str, float] | Sequence[float]) -> GaitCommand:
    """Accept a gait name, an interpolation spec, or explicit leg phases."""
    if isinstance(value, str):
        if "->" in value:
            head, _, tail = value.partition("->")
            gait, _, blend = tail.partition("@")
            return interpolate_command(head, gait, float(blend or 1.0))
        return command_from_gait(value)
    if isinstance(value, Mapping):
        return GaitCommand(
            leg_phases=tuple(float(value[foot]) for foot in FOOT_NAMES),
            label="custom",
        )
    return GaitCommand(
        leg_phases=tuple(float(item) for item in value),
        label="custom",
    )


__all__ = [
    "COMMANDABLE_GAITS",
    "GAIT_MATCH_SCALE",
    "GaitCommand",
    "assert_morphology_independent",
    "command_from_gait",
    "command_table",
    "coordinate_match_score",
    "contact_agreement_signal",
    "coordinates_of",
    "cpg_phase_offsets",
    "gait_coordinate_solver",
    "gait_match_reward",
    "gait_plane",
    "instantaneous_gait_coordinate",
    "interpolate_command",
    "match_score",
    "parse_command",
    "transition_schedule",
    "temporal_gait_reward",
    "temporal_gait_components",
]
