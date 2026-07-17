"""Shared IMU semantics for simulation and deployment observation contracts."""
from __future__ import annotations

import numpy as np


SPECIFIC_FORCE_CONTRACT = (
    "normalized-specific-force-v2: world-frame linear-velocity difference "
    "rotated into the current body frame, minus projected gravity"
)


def normalized_specific_force(
    current_world_velocity: np.ndarray,
    previous_world_velocity: np.ndarray,
    world_to_current_body_rotation: np.ndarray,
    projected_gravity_body: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Reference calculation that does not confuse body rotation with acceleration."""
    current = np.asarray(current_world_velocity, dtype=float)
    previous = np.asarray(previous_world_velocity, dtype=float)
    rotation = np.asarray(world_to_current_body_rotation, dtype=float)
    gravity = np.asarray(projected_gravity_body, dtype=float)
    if current.shape != (3,) or previous.shape != (3,) or gravity.shape != (3,):
        raise ValueError("velocity and gravity must be three-vectors")
    if rotation.shape != (3, 3):
        raise ValueError("world-to-body rotation must be 3x3")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("IMU finite-difference dt must be positive and finite")
    values = rotation @ ((current - previous) / dt / 9.81) - gravity
    if not np.all(np.isfinite(values)):
        raise ValueError("specific force calculation produced non-finite values")
    return values.astype(np.float32)


__all__ = ["SPECIFIC_FORCE_CONTRACT", "normalized_specific_force"]
