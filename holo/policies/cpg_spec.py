"""Framework-neutral normative CPG constants shared by Torch and MJX/JAX."""
from __future__ import annotations

from math import pi

import numpy as np

from holo.policies.joint_type_policy import JOINT_NAMES


LEG_PHASE_OFFSETS: dict[str, dict[str, float]] = {
    "trot": {"FL": 0.0, "RR": 0.0, "FR": pi, "RL": pi},
    "pace": {"FL": 0.0, "RL": 0.0, "FR": pi, "RR": pi},
    "bound": {"FL": 0.0, "FR": 0.0, "RL": pi, "RR": pi},
    "pronk": {"FL": 0.0, "FR": 0.0, "RL": 0.0, "RR": 0.0},
}
PART_PHASE_OFFSETS = {"hip": pi / 2.0, "thigh": 0.0, "calf": pi}
PART_AMPLITUDES = {"hip": 0.18, "thigh": 0.45, "calf": 0.55}
SIDE_SIGNS = {"FL": 1.0, "RL": 1.0, "FR": -1.0, "RR": -1.0}


def cpg_action_numpy(
    base_phase: float,
    leg_phases: dict[str, float],
    *,
    amplitude_scale: float = 1.0,
) -> np.ndarray:
    """Framework-neutral reference for the normative 12-joint CPG action."""
    if amplitude_scale <= 0.0 or not np.isfinite(amplitude_scale):
        raise ValueError("CPG amplitude scale must be positive and finite")
    actions = []
    for joint_name in JOINT_NAMES:
        leg, part, _ = joint_name.split("_", maxsplit=2)
        sign = SIDE_SIGNS[leg] if part == "hip" else 1.0
        phase = base_phase + leg_phases[leg] + PART_PHASE_OFFSETS[part]
        actions.append(
            sign * amplitude_scale * PART_AMPLITUDES[part] * np.sin(phase)
        )
    return np.clip(np.asarray(actions, dtype=np.float32), -1.0, 1.0)


__all__ = [
    "LEG_PHASE_OFFSETS", "PART_AMPLITUDES", "PART_PHASE_OFFSETS", "SIDE_SIGNS",
    "cpg_action_numpy",
]
