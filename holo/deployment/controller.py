"""Single action-to-target contract for simulation, export, and hardware.

Backends may own their simulators, but they must not independently reinvent the
action clamp, slew limiter, target clip, or initial previous action.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DeploymentControllerSpec:
    policy_action_scale: float = 0.75
    action_magnitude_limit: float = 0.65
    action_slew_limit: float = 0.10
    initial_previous_action: float = 0.0
    home_pose: tuple[float, ...] = (0.0, 0.9, -1.8) * 4
    joint_half_ranges: tuple[float, ...] = (0.30, 0.55, 0.60) * 4
    joint_signs: tuple[float, ...] = (1.0,) * 12
    position_lower: tuple[float, ...] = (-0.30, 0.35, -2.40) * 4
    position_upper: tuple[float, ...] = (0.30, 1.45, -1.20) * 4
    kp: float = 25.0
    kd: float = 0.5
    control_hz: float = 50.0
    max_tilt_rad: float = 0.45
    max_joint_velocity_rad_s: float = 12.0
    max_state_age_s: float = 0.05

    def digest(self) -> str:
        def encode_array(value: object) -> object:
            """Serialize NumPy/JAX numeric leaves without changing the contract."""
            try:
                array = np.asarray(value)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    f"controller contract contains a non-serializable {type(value).__name__}"
                ) from error
            return array.item() if array.ndim == 0 else array.tolist()

        encoded = json.dumps(
            asdict(self),
            default=encode_array,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(encoded).hexdigest()


def apply_action_filter(raw_normalized: Any, previous_applied: Any, spec: DeploymentControllerSpec = DeploymentControllerSpec()) -> dict[str, np.ndarray]:
    """Transform normalized policy output and return every intermediate stage."""
    raw = np.asarray(raw_normalized, dtype=np.float32)
    previous = np.asarray(previous_applied, dtype=np.float32)
    if raw.shape != previous.shape or raw.ndim != 1 or raw.size != 12:
        raise ValueError("raw and previous actions must be matching 12-joint vectors")
    if not np.isfinite(raw).all() or not np.isfinite(previous).all():
        raise ValueError("non-finite controller action")
    scaled = raw * spec.policy_action_scale
    magnitude_clipped = np.clip(scaled, -spec.action_magnitude_limit, spec.action_magnitude_limit)
    applied = previous + np.clip(
        magnitude_clipped - previous,
        -spec.action_slew_limit,
        spec.action_slew_limit,
    )
    home = np.asarray(spec.home_pose, dtype=np.float32)
    half_range = np.asarray(spec.joint_half_ranges, dtype=np.float32)
    target_unclipped = home + half_range * np.asarray(spec.joint_signs, dtype=np.float32) * applied
    target = np.clip(target_unclipped, np.asarray(spec.position_lower, dtype=np.float32), np.asarray(spec.position_upper, dtype=np.float32))
    correction = applied - scaled
    return {
        "raw_normalized_action": raw,
        "scaled_action": scaled,
        "magnitude_clipped_action": magnitude_clipped,
        "slew_limited_action": applied,
        "previous_applied_action": previous,
        "final_joint_target": target,
        "filter_active_per_joint": np.abs(correction) > 1e-7,
        "maximum_filter_correction": np.asarray(float(np.max(np.abs(correction))), dtype=np.float32),
    }


def apply_action_filter_jax(raw_normalized: Any, previous_applied: Any, spec: DeploymentControllerSpec = DeploymentControllerSpec()) -> dict[str, Any]:
    """JAX equivalent of :func:`apply_action_filter` for MJX rollouts.

    Kept as a separate small primitive so a JIT trace cannot accidentally
    diverge from the serializable NumPy/hardware contract.
    """
    import jax.numpy as jnp

    raw = jnp.asarray(raw_normalized, dtype=jnp.float32)
    previous = jnp.asarray(previous_applied, dtype=jnp.float32)
    scaled = raw * spec.policy_action_scale
    magnitude_clipped = jnp.clip(scaled, -spec.action_magnitude_limit, spec.action_magnitude_limit)
    applied = previous + jnp.clip(magnitude_clipped - previous, -spec.action_slew_limit, spec.action_slew_limit)
    target = jnp.clip(
        jnp.asarray(spec.home_pose, dtype=jnp.float32) + jnp.asarray(spec.joint_half_ranges, dtype=jnp.float32) * jnp.asarray(spec.joint_signs, dtype=jnp.float32) * applied,
        jnp.asarray(spec.position_lower, dtype=jnp.float32),
        jnp.asarray(spec.position_upper, dtype=jnp.float32),
    )
    correction = applied - scaled
    return {
        "raw_normalized_action": raw,
        "scaled_action": scaled,
        "magnitude_clipped_action": magnitude_clipped,
        "slew_limited_action": applied,
        "previous_applied_action": previous,
        "final_joint_target": target,
        "filter_active_per_joint": jnp.abs(correction) > 1e-7,
        "maximum_filter_correction": jnp.max(jnp.abs(correction)),
    }


def apply_action_filter_torch(raw_normalized: Any, previous_applied: Any, spec: DeploymentControllerSpec = DeploymentControllerSpec()) -> dict[str, Any]:
    """Torch equivalent used by the independent PhysX evaluator."""
    import torch

    raw = raw_normalized.to(dtype=torch.float32)
    previous = previous_applied.to(dtype=torch.float32)
    scaled = raw * spec.policy_action_scale
    magnitude_clipped = torch.clamp(scaled, -spec.action_magnitude_limit, spec.action_magnitude_limit)
    applied = previous + torch.clamp(magnitude_clipped - previous, -spec.action_slew_limit, spec.action_slew_limit)
    home = torch.as_tensor(spec.home_pose, device=raw.device, dtype=raw.dtype)
    half_range = torch.as_tensor(spec.joint_half_ranges, device=raw.device, dtype=raw.dtype)
    lower = torch.as_tensor(spec.position_lower, device=raw.device, dtype=raw.dtype)
    upper = torch.as_tensor(spec.position_upper, device=raw.device, dtype=raw.dtype)
    signs = torch.as_tensor(spec.joint_signs, device=raw.device, dtype=raw.dtype)
    target = torch.maximum(torch.minimum(home + half_range * signs * applied, upper), lower)
    correction = applied - scaled
    return {
        "raw_normalized_action": raw,
        "scaled_action": scaled,
        "magnitude_clipped_action": magnitude_clipped,
        "slew_limited_action": applied,
        "previous_applied_action": previous,
        "final_joint_target": target,
        "filter_active_per_joint": torch.abs(correction) > 1e-7,
        "maximum_filter_correction": torch.max(torch.abs(correction)),
    }
