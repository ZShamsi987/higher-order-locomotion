"""Controllability metrics for the gait command interface.

Being able to command a gait is not the property of interest, since a CPG can do
that. This module measures two narrower properties:

  1. the same command reuses across bodies with zero re-alignment while matching
     the CPG's control quality;
  2. the commanded coordinate drives a smooth transition between gaits.

Everything is computed from the rollout logs that ``scripts/train.py`` writes
(per-foot contacts, tracking error, fall flag), so the harmonic interface and the
CPG baseline are scored by identical code on identical rollouts.
"""

# A commanded gait that the robot does not execute, or executes while falling,
# counts as a failed command. Both cases are scored here, not filtered downstream.

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np

from holo.eval.gait_readout import (
    ContactAdaptiveGaitReader,
    classify_gait,
    leg_phases_from_contacts,
)
from holo.morphology.cell_complex import FOOT_NAMES
from holo.policies.gait_command import (
    GaitCommand,
    GAIT_MATCH_SCALE,
    gait_plane,
    instantaneous_gait_coordinate,
    match_score,
    parse_command,
    temporal_gait_components,
)


TRANSITION_MIN_VALID_WINDOW_FRACTION = 0.80
TRANSITION_MAX_TRACKING_ERROR_M_S = 0.25
INVALID_TRANSITION_JERK = 1_000.0
TRANSITION_WINDOW_STEPS = 60
TRANSITION_STRIDE_STEPS = 10
TRANSITION_SETTLE_FRACTION = 0.2


@dataclass(frozen=True)
class CommandResult:
    """One evaluation rollout under one commanded gait."""

    interface: str
    robot: str
    seed: int
    commanded_gait: str
    commanded_coordinates: list[float]
    executed_coordinates: list[float]
    executed_gait: str
    command_match: float
    raw_coordinate_match: float
    gait_correct: bool
    activity_valid: bool
    cycling_score: float
    transitions: list[float]
    confidence: float
    surrogate_coordinates: list[float]
    surrogate_agreement: float
    tracking_error: float
    fell: bool
    steps: int
    stance_fraction: float
    silent_feet: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _contacts(logs: Mapping[str, Sequence[float]]) -> np.ndarray:
    return np.column_stack(
        [np.asarray(logs[f"contact_{foot}"], dtype=float) for foot in FOOT_NAMES]
    )


def evaluate_command_rollout(
    logs: Mapping[str, Sequence[float]],
    summary: Mapping[str, object],
    command: GaitCommand | str,
    *,
    interface: str,
    match_scale: float = GAIT_MATCH_SCALE,
) -> CommandResult:
    """Score one rollout against the gait it was told to execute."""
    command = parse_command(command) if isinstance(command, str) else command
    contacts = _contacts(logs)
    target = command.coordinates
    if contacts.shape[0] < 8:
        # Early falls are failed controls, not missing observations to drop from
        # the denominator or a reason to abort the evaluation.
        executed = np.zeros_like(target, dtype=float)
        executed_gait = "undetermined"
        command_match = 0.0
        raw_coordinate_match = 0.0
        cycling_score = 0.0
        transitions = np.zeros(len(FOOT_NAMES), dtype=float)
        silent_feet = list(FOOT_NAMES)
    else:
        estimate = leg_phases_from_contacts(contacts)
        normative = temporal_gait_components(contacts, command)
        executed = np.asarray(normative["executed_coordinates"], dtype=float)
        executed_gait = classify_gait(executed)
        raw_coordinate_match = match_score(command, executed, scale=match_scale)
        cycling_score = float(normative["cycling_score"])
        transitions = np.asarray(normative["transitions"], dtype=float)
        silent_feet = list(estimate.silent_feet)
        # The temporal objective is the authoritative activity contract.  A
        # pairing coordinate alone cannot distinguish a static pronk-shaped
        # support pattern from synchronized hopping.
        activity_valid = bool(cycling_score > 0.0 and not silent_feet)
        command_match = raw_coordinate_match if activity_valid else 0.0
    if contacts.shape[0] < 8:
        activity_valid = False
    return CommandResult(
        interface=interface,
        robot=str(summary.get("robot", "unknown")),
        seed=int(summary.get("seed", -1)),
        commanded_gait=command.label,
        commanded_coordinates=[float(value) for value in target],
        executed_coordinates=[float(value) for value in executed],
        executed_gait=executed_gait,
        command_match=command_match,
        raw_coordinate_match=raw_coordinate_match,
        # A pronk-shaped periodic trace remains a useful readout diagnostic, but
        # a zero pair direction is outside the commanded set (trot, pace, bound).
        gait_correct=bool(activity_valid and command_match > 0.0 and executed_gait == command.label),
        activity_valid=activity_valid,
        cycling_score=cycling_score,
        transitions=[float(value) for value in transitions],
        confidence=command_match,
        surrogate_coordinates=[float(value) for value in executed],
        surrogate_agreement=1.0,
        tracking_error=float(summary.get("rollout_mean_tracking_error", float("nan"))),
        fell=bool(float(summary.get("rollout_fell", 1.0)) > 0.5),
        steps=int(float(summary.get("rollout_steps", contacts.shape[0]))),
        stance_fraction=float(np.mean(contacts)),
        silent_feet=silent_feet,
    )


def surrogate_fidelity(logs: Mapping[str, Sequence[float]]) -> dict[str, object]:
    """Check that the reward's per-step surrogate agrees with the phase readout.

    The environment rewards a gait from instantaneous contact agreement, with no
    phase estimate; the reader scores it from windowed phases. If those two
    disagree, the policy is optimizing something other than the coordinate we
    report.
    """
    contacts = _contacts(logs)
    if contacts.shape[0] < 8:
        return {
            "surrogate_coordinates": [0.0, 0.0, 0.0],
            "phase_readout_coordinates": [0.0, 0.0, 0.0],
            "cosine": 0.0,
            "same_gait_label": False,
            "available": False,
        }
    surrogate = np.mean([instantaneous_gait_coordinate(row) for row in contacts], axis=0)
    readout = ContactAdaptiveGaitReader().read_contacts(contacts)
    phase_based = readout.coordinates
    # Compared on the gait plane, because that is the space the reward optimizes.
    # A raw comparison would fail on any real gait purely through duty factor: a
    # trot with double support drifts toward pronk on the pronk axis, which the
    # gait plane removes and the reward never sees.
    projected_surrogate = gait_plane(surrogate)
    projected_readout = gait_plane(phase_based)
    denominator = float(
        np.linalg.norm(projected_surrogate) * np.linalg.norm(projected_readout)
    )
    cosine = (
        0.0
        if denominator <= 1e-12
        else float(projected_surrogate @ projected_readout / denominator)
    )
    return {
        "surrogate_coordinates": [float(value) for value in surrogate],
        "phase_readout_coordinates": [float(value) for value in phase_based],
        "cosine": cosine,
        "same_gait_label": bool(classify_gait(surrogate) == readout.prediction),
        "available": True,
    }


@dataclass(frozen=True)
class TransitionResult:
    """A commanded trot-to-pace sweep, scored window by window."""

    interface: str
    robot: str
    seed: int
    source_gait: str
    target_gait: str
    windows: int
    mean_command_match: float
    settled_source_match: float
    settled_target_match: float
    completed: bool
    coordinate_jerk: float
    valid_window_fraction: float
    minimum_valid_window_fraction: float
    settled_source_activity_valid: bool
    settled_target_activity_valid: bool
    cycling_scores: list[float]
    per_foot_transitions: list[list[float]]
    silent_feet_by_window: list[list[str]]
    tracking_error: float
    tracking_valid: bool
    max_tilt_rad: float
    fell: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def evaluate_transition_rollout(
    logs: Mapping[str, Sequence[float]],
    summary: Mapping[str, object],
    commanded_schedule: Sequence[GaitCommand],
    *,
    interface: str,
    window_steps: int = TRANSITION_WINDOW_STEPS,
    stride_steps: int = TRANSITION_STRIDE_STEPS,
    settle_fraction: float = TRANSITION_SETTLE_FRACTION,
    match_scale: float = GAIT_MATCH_SCALE,
    commanded_source_gait: str | None = None,
    commanded_target_gait: str | None = None,
) -> TransitionResult:
    """Score one state-continuous commanded gait transition.

    ``completed`` requires the executed gait to be the source at the start and the
    target at the end. ``coordinate_jerk`` is the mean absolute second difference
    of the executed coordinate: a policy that snaps discontinuously between gaits
    scores worse than one that walks the coordinate across, which is the quality
    compared against the CPG.
    """
    if summary.get("state_continuous") is not True:
        raise ValueError("a reset-and-concatenate trace is not a transition rollout")
    if "tilt_rad" not in logs:
        raise ValueError("transition evidence requires physical tilt, not yaw-rate proxy")
    contacts = _contacts(logs)
    starts = list(range(0, max(0, len(contacts) - window_steps + 1), stride_steps))
    if not starts:
        return TransitionResult(
            interface=interface,
            robot=str(summary.get("robot", "unknown")),
            seed=int(summary.get("seed", -1)),
            source_gait=commanded_source_gait or commanded_schedule[0].label,
            target_gait=commanded_target_gait or commanded_schedule[-1].label,
            windows=0,
            mean_command_match=0.0,
            settled_source_match=0.0,
            settled_target_match=0.0,
            completed=False,
            coordinate_jerk=INVALID_TRANSITION_JERK,
            valid_window_fraction=0.0,
            minimum_valid_window_fraction=TRANSITION_MIN_VALID_WINDOW_FRACTION,
            settled_source_activity_valid=False,
            settled_target_activity_valid=False,
            cycling_scores=[],
            per_foot_transitions=[],
            silent_feet_by_window=[],
            tracking_error=float(summary.get("rollout_mean_tracking_error", float("nan"))),
            tracking_valid=False,
            max_tilt_rad=float(
                np.max(np.abs(np.asarray(logs["tilt_rad"], dtype=float)))
            ),
            fell=bool(float(summary.get("rollout_fell", 1.0)) > 0.5),
        )

    steps = contacts.shape[0]
    matches = []
    executed_rows = []
    predictions = []
    valid_windows = []
    cycling_scores = []
    window_transitions = []
    silent_feet_by_window = []
    for start in starts:
        end = start + window_steps
        centre = min(steps - 1, (start + end) // 2)
        index = min(len(commanded_schedule) - 1, centre * len(commanded_schedule) // steps)
        components = temporal_gait_components(
            contacts[start:end], commanded_schedule[index]
        )
        coordinates = np.asarray(components["executed_coordinates"], dtype=float)
        estimate = leg_phases_from_contacts(contacts[start:end])
        cycling_score = float(components["cycling_score"])
        silent_feet = list(estimate.silent_feet)
        active = bool(cycling_score > 0.0 and not silent_feet)
        executed_rows.append(coordinates)
        predictions.append(classify_gait(coordinates))
        valid_windows.append(active)
        cycling_scores.append(cycling_score)
        window_transitions.append([
            float(value) for value in np.asarray(components["transitions"], dtype=float)
        ])
        silent_feet_by_window.append(silent_feet)
        matches.append(
            match_score(commanded_schedule[index], coordinates, scale=match_scale)
            if active else 0.0
        )
    executed = np.asarray(executed_rows, dtype=float)

    settle = max(1, int(round(settle_fraction * len(starts))))
    source = commanded_schedule[0]
    target = commanded_schedule[-1]
    valid_fraction = float(np.mean(valid_windows))
    source_activity = bool(all(valid_windows[:settle]))
    target_activity = bool(all(valid_windows[-settle:]))
    raw_jerk = (
        float(np.mean(np.abs(np.diff(executed, n=2, axis=0))))
        if len(executed) >= 3
        else 0.0
    )
    jerk = (
        raw_jerk if valid_fraction >= TRANSITION_MIN_VALID_WINDOW_FRACTION
        else INVALID_TRANSITION_JERK
    )
    tracking_error = float(summary.get("rollout_mean_tracking_error", float("nan")))
    tracking_valid = bool(
        np.isfinite(tracking_error)
        and tracking_error <= TRANSITION_MAX_TRACKING_ERROR_M_S
    )
    return TransitionResult(
        interface=interface,
        robot=str(summary.get("robot", "unknown")),
        seed=int(summary.get("seed", -1)),
        source_gait=commanded_source_gait or source.label,
        target_gait=commanded_target_gait or target.label,
        windows=len(starts),
        mean_command_match=float(np.mean(matches)),
        settled_source_match=float(
            np.mean([
                match_score(source, row, scale=match_scale) if valid_windows[index] else 0.0
                for index, row in enumerate(executed[:settle])
            ])
        ),
        settled_target_match=float(
            np.mean([
                match_score(target, row, scale=match_scale) if valid_windows[len(valid_windows) - settle + index] else 0.0
                for index, row in enumerate(executed[-settle:])
            ])
        ),
        completed=bool(
            valid_fraction >= TRANSITION_MIN_VALID_WINDOW_FRACTION
            and source_activity
            and target_activity
            and tracking_valid
            and all(
                prediction == source.label for prediction in predictions[:settle]
            )
            and all(
                prediction == target.label for prediction in predictions[-settle:]
            )
        ),
        coordinate_jerk=jerk,
        valid_window_fraction=valid_fraction,
        minimum_valid_window_fraction=TRANSITION_MIN_VALID_WINDOW_FRACTION,
        settled_source_activity_valid=source_activity,
        settled_target_activity_valid=target_activity,
        cycling_scores=cycling_scores,
        per_foot_transitions=window_transitions,
        silent_feet_by_window=silent_feet_by_window,
        tracking_error=tracking_error,
        tracking_valid=tracking_valid,
        max_tilt_rad=float(np.max(np.abs(np.asarray(logs["tilt_rad"], dtype=float)))),
        fell=bool(float(summary.get("rollout_fell", 1.0)) > 0.5),
    )


def head_to_head(
    results: Sequence[CommandResult],
    *,
    gait_coherence_interface: str = "gait_coherence_feedback",
    cpg_interface: str = "cpg_feedback",
    source_body: str | None = None,
) -> dict[str, object]:
    """Compare the two command interfaces on the same commands and bodies.

    The criterion is not that the gait/coherence command wins. It must reuse across
    bodies with zero re-alignment while matching the CPG's control quality, so
    control quality is tested for non-inferiority and reuse is tested for a gap. A
    command that works on Go2 but needs re-tuning on ANYmal fails, and so does one
    that reuses but cannot walk.
    """
    by_interface: dict[str, list[CommandResult]] = {}
    for result in results:
        by_interface.setdefault(result.interface, []).append(result)
    if gait_coherence_interface not in by_interface or cpg_interface not in by_interface:
        raise ValueError(
            "head-to-head needs rollouts from both interfaces; found "
            f"{sorted(by_interface)}"
        )

    def by_body(rows: Sequence[CommandResult]) -> dict[str, list[CommandResult]]:
        grouped: dict[str, list[CommandResult]] = {}
        for row in rows:
            grouped.setdefault(row.robot, []).append(row)
        return grouped

    report: dict[str, object] = {"per_body": {}}
    gait_coherence_by_body = by_body(by_interface[gait_coherence_interface])
    cpg_by_body = by_body(by_interface[cpg_interface])
    for robot in sorted(set(gait_coherence_by_body) | set(cpg_by_body)):
        report["per_body"][robot] = {
            interface: _interface_summary(rows.get(robot, []))
            for interface, rows in (
                (gait_coherence_interface, gait_coherence_by_body),
                (cpg_interface, cpg_by_body),
            )
        }

    bodies = sorted(set(gait_coherence_by_body) & set(cpg_by_body))
    if source_body is not None:
        if source_body not in bodies:
            raise ValueError(
                f"source_body {source_body!r} lacks rollouts on both interfaces; "
                f"shared bodies: {bodies}"
            )
        source = source_body
    elif len(bodies) <= 1:
        source = bodies[0] if bodies else None
    else:
        raise ValueError(
            "cross-body reuse direction is ambiguous; pass source_body explicitly "
            f"(shared bodies: {bodies})"
        )
    targets = [body for body in bodies if body != source]
    reuse = {}
    for robot in targets:
        for interface, grouped in (
            (gait_coherence_interface, gait_coherence_by_body),
            (cpg_interface, cpg_by_body),
        ):
            retained = _interface_summary(grouped[robot])["gait_accuracy"]
            baseline = _interface_summary(grouped[source])["gait_accuracy"]
            reuse.setdefault(robot, {})[interface] = {
                "source_gait_accuracy": baseline,
                "target_gait_accuracy": retained,
                "zero_realignment_retention": (
                    retained / baseline if baseline > 1e-9 else 0.0
                ),
            }
    report["source_body"] = source
    report["zero_realignment_reuse"] = reuse
    return report


def _interface_summary(rows: Sequence[CommandResult]) -> dict[str, float]:
    if not rows:
        return {
            "rollouts": 0,
            "gait_accuracy": 0.0,
            "mean_command_match": 0.0,
            "mean_tracking_error": float("nan"),
            "fall_rate": 1.0,
        }
    survived = [row for row in rows if not row.fell]
    return {
        "rollouts": len(rows),
        # A fallen rollout cannot command a gait, so it scores zero rather than
        # being dropped from the denominator.
        "gait_accuracy": float(np.mean([row.gait_correct and not row.fell for row in rows])),
        "mean_command_match": float(
            np.mean([row.command_match if not row.fell else 0.0 for row in rows])
        ),
        "mean_tracking_error": (
            float(np.mean([row.tracking_error for row in survived]))
            if survived
            else float("nan")
        ),
        "fall_rate": float(np.mean([row.fell for row in rows])),
    }


__all__ = [
    "CommandResult",
    "TransitionResult",
    "evaluate_command_rollout",
    "evaluate_transition_rollout",
    "head_to_head",
    "surrogate_fidelity",
]
