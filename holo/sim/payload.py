"""Shared payload treatments for CPU and MJX morphology stress tests.

A payload is either symmetric or laterally offset. Keeping the placement
vocabulary and rigid-body update in one module keeps the CPU and accelerator
simulators from implementing different treatments.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np


PAYLOAD_PLACEMENTS: Mapping[str, tuple[float, float, float]] = {
    "symmetric": (0.0, 0.0, 0.0),
    "left": (0.0, 0.16, 0.0),
    "right": (0.0, -0.16, 0.0),
}


def payload_offset_xyz(placement: str) -> tuple[float, float, float]:
    """Return the registered body-frame payload offset for ``placement``."""

    try:
        return PAYLOAD_PLACEMENTS[placement]
    except KeyError as exc:
        raise ValueError(
            f"payload placement must be one of {tuple(PAYLOAD_PLACEMENTS)}"
        ) from exc


def apply_lumped_payload(
    body_mass: float,
    body_inertia: np.ndarray,
    body_com_xyz: np.ndarray,
    payload_mass: float,
    payload_offset_xyz: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Combine an existing body with a point-mass payload.

    ``body_inertia`` is the simulator's three principal moments about the
    original COM.  The returned inertia remains diagonal by retaining the
    diagonal of the exact parallel-axis update, which matches MuJoCo's
    principal-moment storage without inventing an unbound body-frame rotation.
    """

    mass = float(body_mass)
    payload = float(payload_mass)
    inertia = np.asarray(body_inertia, dtype=float)
    original_com = np.asarray(body_com_xyz, dtype=float)
    offset = np.asarray(payload_offset_xyz, dtype=float)
    if mass <= 0.0 or payload <= 0.0:
        raise ValueError("body and payload masses must be positive")
    if inertia.shape != (3,) or original_com.shape != (3,) or offset.shape != (3,):
        raise ValueError("payload rigid-body vectors must each have shape (3,)")
    if not np.isfinite(np.concatenate((inertia, original_com, offset))).all():
        raise ValueError("payload rigid-body inputs must be finite")
    if np.any(inertia <= 0.0):
        raise ValueError("body inertia must be positive")

    combined_mass = mass + payload
    combined_com = (mass * original_com + payload * offset) / combined_mass
    body_shift = original_com - combined_com
    payload_shift = offset - combined_com
    identity = np.eye(3)
    body_parallel_axis = mass * (
        float(body_shift @ body_shift) * identity - np.outer(body_shift, body_shift)
    )
    payload_parallel_axis = payload * (
        float(payload_shift @ payload_shift) * identity
        - np.outer(payload_shift, payload_shift)
    )
    combined_inertia = np.diag(inertia) + body_parallel_axis + payload_parallel_axis
    return combined_mass, np.diag(combined_inertia), combined_com


__all__ = [
    "PAYLOAD_PLACEMENTS",
    "apply_lumped_payload",
    "payload_offset_xyz",
]
