"""Pure actuator-envelope helpers shared by evaluation and tests."""
from __future__ import annotations

import numpy as np


def effective_torque_limits(
    nominal_limits: np.ndarray, motor_force_scale: float
) -> np.ndarray:
    limits = np.asarray(nominal_limits, dtype=float)
    if limits.ndim != 1 or np.any(~np.isfinite(limits)) or np.any(limits <= 0.0):
        raise ValueError("nominal torque limits must be a positive finite vector")
    if not np.isfinite(motor_force_scale) or motor_force_scale <= 0.0:
        raise ValueError("motor force scale must be positive and finite")
    return limits * float(motor_force_scale)


__all__ = ["effective_torque_limits"]
