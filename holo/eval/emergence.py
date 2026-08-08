"""Contact-based gait-emergence analysis across training checkpoints.

Measures the training step at which a policy settles into a persistent diagonal
gait, e.g. to test whether a morphology-symmetry constraint changes that timing.
Only physical foot contacts and viability diagnostics are consumed; reward,
architecture labels, and transfer scores cannot influence the gait classification.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from collections.abc import Mapping, Sequence

import numpy as np

from holo.eval.gait_readout import leg_phases_from_contacts
from holo.morphology.cell_complex import FOOT_NAMES
from holo.morphology.gait_homology import LEG_PHASE_PATTERNS, PURE_GAIT_NAMES


EMERGENCE_PROTOCOL = "contact-emergence-v1"


@dataclass(frozen=True)
class EmergenceSpec:
    """Analysis constants, fixed in advance; their digest is stored with each result."""

    analysis_window_steps: int = 256
    rollout_steps: int = 400
    command_vx_m_s: float = 0.40
    minimum_mean_forward_speed_m_s: float = 0.20
    minimum_instantaneous_forward_speed_m_s: float = 0.05
    minimum_touchdowns_per_foot: int = 2
    trot_distance_threshold_cycles: float = 0.12
    persistence_checkpoints: int = 3

    def validate(self) -> None:
        if self.analysis_window_steps < 32 or self.analysis_window_steps > self.rollout_steps:
            raise ValueError("emergence analysis window must fit inside the rollout")
        if not 0.0 < self.trot_distance_threshold_cycles < 0.5:
            raise ValueError("trot distance threshold must lie in (0, 0.5)")
        if self.persistence_checkpoints < 2:
            raise ValueError("emergence requires at least two consecutive checkpoints")
        if self.minimum_touchdowns_per_foot < 1:
            raise ValueError("every foot must touch down at least once")

    def payload(self) -> dict[str, object]:
        self.validate()
        return {"protocol": EMERGENCE_PROTOCOL, **asdict(self)}

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.payload(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


DEFAULT_EMERGENCE_SPEC = EmergenceSpec()

# With 17 evaluations over the 8.192M-step training budget, callbacks land on
# exact 512k multiples.  The retained targets are log-spaced through 4.096M,
# plus one late persistence checkpoint and the exact endpoint.  Standard Brax
# evaluator rollouts are disabled in this mode; fixed contact rollouts are run
# once per retained checkpoint by the contact-emergence extractor.
DEFAULT_CHECKPOINT_STEPS = (
    0,
    512_000,
    1_024_000,
    2_048_000,
    4_096_000,
    6_144_000,
    8_192_000,
)


def emergence_checkpoint_steps(
    num_timesteps: int, evals: int
) -> tuple[int, ...]:
    """Log-spaced checkpoint grid on exact evaluator boundaries, for any budget.

    ``DEFAULT_CHECKPOINT_STEPS`` is the fixed grid for the 8.192M-step budget;
    this function generalises it so that longer runs can be instrumented.

    Brax runs ``evals - 1`` training epochs and invokes the callback on each
    boundary, so every returned step is an exact multiple of the epoch quantum.
    Calling this with (8_192_000, 17) reproduces ``DEFAULT_CHECKPOINT_STEPS``.
    """
    if evals < 2:
        raise ValueError("evals must be at least 2 to define an epoch boundary")
    epochs = evals - 1
    if num_timesteps % epochs:
        raise ValueError(
            f"num_timesteps={num_timesteps} is not divisible by {epochs} "
            "epochs; callbacks would not land on exact boundaries"
        )
    quantum = num_timesteps // epochs
    multiples = {0, epochs, round(0.75 * epochs)}
    power = 1
    while power <= epochs:
        multiples.add(power)
        power *= 2
    return tuple(sorted(multiple * quantum for multiple in multiples))


def _wrap_cycles(value: float | np.ndarray) -> np.ndarray:
    """Map cycle offsets to the signed interval [-0.5, 0.5)."""
    values = np.asarray(value, dtype=float)
    return (values + 0.5) % 1.0 - 0.5


def phase_offset_vector(phases: Mapping[str, float]) -> np.ndarray:
    """Return diagonal-pair and front-pair offsets in cycles.

    The three entries are Δ(FL,RR), Δ(FR,RL), and Δ(FL,FR).  Absolute phase is
    eliminated before any gait decision.
    """
    return _wrap_cycles(
        np.asarray(
            [
                (phases["RR"] - phases["FL"]) / (2.0 * np.pi),
                (phases["RL"] - phases["FR"]) / (2.0 * np.pi),
                (phases["FR"] - phases["FL"]) / (2.0 * np.pi),
            ]
        )
    )


def gait_phase_prototypes() -> dict[str, np.ndarray]:
    return {
        gait: phase_offset_vector(LEG_PHASE_PATTERNS[gait])
        for gait in PURE_GAIT_NAMES
    }


def circular_distance_cycles(measured: Sequence[float], target: Sequence[float]) -> float:
    difference = _wrap_cycles(np.asarray(measured) - np.asarray(target))
    return float(np.sqrt(np.mean(difference**2)))


def _contact_matrix(logs: Mapping[str, Sequence[object]]) -> np.ndarray:
    try:
        matrix = np.column_stack(
            [np.asarray(logs[f"contact_{foot}"], dtype=float) for foot in FOOT_NAMES]
        )
    except KeyError as exc:
        raise ValueError(f"emergence rollout lacks contact trace {exc.args[0]!r}") from exc
    if matrix.ndim != 2 or matrix.shape[1] != len(FOOT_NAMES):
        raise ValueError("emergence contact trace must have four foot columns")
    return (matrix > 0.5).astype(float)


def analyze_emergence_checkpoint(
    logs: Mapping[str, Sequence[object]],
    *,
    training_step: int,
    spec: EmergenceSpec = DEFAULT_EMERGENCE_SPEC,
) -> dict[str, object]:
    """Measure one checkpoint without looking at reward or architecture."""
    spec.validate()
    contacts = _contact_matrix(logs)
    velocity = np.asarray(logs["forward_velocity"], dtype=float)
    fallen = np.asarray(logs["terminated_by_fall"], dtype=float)
    available = min(len(contacts), len(velocity), len(fallen))
    if available < spec.analysis_window_steps:
        return {
            "training_step": int(training_step),
            "valid": False,
            "invalid_reason": "short_rollout",
            "available_steps": int(available),
            "spec_sha256": spec.digest(),
        }

    window = slice(available - spec.analysis_window_steps, available)
    contacts = contacts[window]
    velocity = velocity[window]
    fallen = fallen[window]
    phase_estimate = leg_phases_from_contacts(contacts, minimum_cycles=1.0)
    measured = phase_offset_vector(phase_estimate.phases)
    prototypes = gait_phase_prototypes()
    distances = {
        gait: circular_distance_cycles(measured, prototype)
        for gait, prototype in prototypes.items()
    }
    touchdown_counts = {
        foot: int(
            np.sum(
                (contacts[1:, index] > 0.5)
                & (contacts[:-1, index] <= 0.5)
            )
        )
        for index, foot in enumerate(FOOT_NAMES)
    }
    cycling = all(
        count >= spec.minimum_touchdowns_per_foot
        for count in touchdown_counts.values()
    )
    viability = bool(
        np.max(fallen) <= 0.0
        and np.mean(velocity) >= spec.minimum_mean_forward_speed_m_s
        and np.min(velocity) >= spec.minimum_instantaneous_forward_speed_m_s
    )
    terminal_gait = min(distances, key=distances.__getitem__)
    return {
        "training_step": int(training_step),
        "valid": True,
        "invalid_reason": None,
        "analysis_window_steps": spec.analysis_window_steps,
        "phase_offsets_cycles": measured.tolist(),
        "phase_distance_cycles": distances,
        "trot_distance_cycles": distances["trot"],
        "terminal_gait": terminal_gait,
        "touchdowns_per_foot": touchdown_counts,
        "every_foot_cycles": cycling,
        "mean_forward_speed_m_s": float(np.mean(velocity)),
        "minimum_forward_speed_m_s": float(np.min(velocity)),
        "fell": bool(np.max(fallen) > 0.0),
        "viability_guard": viability,
        "inside_trot_tolerance": bool(
            viability
            and cycling
            and distances["trot"] < spec.trot_distance_threshold_cycles
        ),
        "spec_sha256": spec.digest(),
    }


def emergence_event(
    checkpoints: Sequence[Mapping[str, object]],
    *,
    training_budget: int,
    spec: EmergenceSpec = DEFAULT_EMERGENCE_SPEC,
) -> dict[str, object]:
    """Apply the persistence rule and preserve right-censoring explicitly."""
    spec.validate()
    ordered = sorted(checkpoints, key=lambda row: int(row["training_step"]))
    flags = [bool(row.get("inside_trot_tolerance", False)) for row in ordered]
    width = spec.persistence_checkpoints
    event_index: int | None = None
    for index in range(0, len(flags) - width + 1):
        if all(flags[index : index + width]):
            event_index = index
            break
    if event_index is None:
        event_step = int(training_budget)
        observed = False
        persistence = 0.0
    else:
        event_step = int(ordered[event_index]["training_step"])
        observed = True
        persistence = float(np.mean(flags[event_index:]))
    terminal = ordered[-1].get("terminal_gait") if ordered else None
    return {
        "protocol": EMERGENCE_PROTOCOL,
        "spec": spec.payload(),
        "spec_sha256": spec.digest(),
        "training_budget": int(training_budget),
        "event_step": event_step,
        "event_observed": observed,
        "right_censored": not observed,
        "persistence_after_emergence": persistence,
        "terminal_gait": terminal,
        "checkpoint_count": len(ordered),
    }


__all__ = [
    "DEFAULT_CHECKPOINT_STEPS",
    "DEFAULT_EMERGENCE_SPEC",
    "EMERGENCE_PROTOCOL",
    "EmergenceSpec",
    "analyze_emergence_checkpoint",
    "circular_distance_cycles",
    "emergence_event",
    "gait_phase_prototypes",
    "phase_offset_vector",
]
