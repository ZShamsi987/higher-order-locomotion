"""Sensor-only, non-learning locomotion controller used as a comparison baseline.

It is an additional baseline, not a replacement for an RL policy. Its input type
contains no simulator body velocity, world pose, privileged contact, or simulator
gait phase.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from holo.deployment.controller import (
    DeploymentControllerSpec,
    apply_action_filter,
    apply_action_filter_jax,
)


LEG_ORDER = ("FL", "FR", "RL", "RR")


class SensorFrame(NamedTuple):
    """One causal deployable measurement frame in canonical joint/foot order."""

    command: object
    joint_positions: object
    joint_velocities: object
    projected_gravity: object
    angular_velocity: object
    estimated_contacts: object
    previous_action: object
    timestep_s: object


class SensorFeedbackControllerState(NamedTuple):
    gait_phase: object
    previous_foot_positions: object
    body_velocity_estimate: object
    previous_contacts: object
    initialized: object


class SensorFeedbackControllerOutput(NamedTuple):
    normalized_action: object
    joint_targets: object
    body_velocity_estimate: object
    gait_phase: object
    state: SensorFeedbackControllerState


@dataclass(frozen=True)
class SensorFeedbackControllerSpec:
    """Controller parameters and robot geometry.

    The four tunable gains are ``frequency_hz``, ``swing_height_fraction``,
    ``velocity_feedback``, and ``attitude_feedback``. All other values are
    morphology or deployment-interface constants.
    """

    frequency_hz: float = 2.0
    swing_height_fraction: float = 0.15
    velocity_feedback: float = 0.5
    attitude_feedback: float = 0.25
    stance_fraction: float = 0.5
    velocity_estimate_alpha: float = 0.5
    standing_command_threshold: float = 0.05
    gyro_damping: float = 0.05
    hip_offset_y_m: float = 0.08
    thigh_length_m: float = 0.21
    calf_length_m: float = 0.21
    hip_locations_m: tuple[tuple[float, float, float], ...] = (
        (0.19, 0.08, 0.0), (0.19, -0.08, 0.0),
        (-0.19, 0.08, 0.0), (-0.19, -0.08, 0.0),
    )
    disabled_leg: str | None = None
    action_filter: DeploymentControllerSpec = DeploymentControllerSpec()

    def __post_init__(self) -> None:
        if self.frequency_hz <= 0.0:
            raise ValueError("controller frequency must be positive")
        if not 0.0 < self.swing_height_fraction <= 0.5:
            raise ValueError("swing-height fraction must lie in (0, 0.5]")
        if self.velocity_feedback < 0.0 or self.attitude_feedback < 0.0:
            raise ValueError("feedback gains must be non-negative")
        if not 0.0 < self.stance_fraction < 1.0:
            raise ValueError("stance fraction must lie in (0, 1)")
        if not 0.0 < self.velocity_estimate_alpha <= 1.0:
            raise ValueError("velocity-estimate alpha must lie in (0, 1]")
        if self.thigh_length_m <= 0.0 or self.calf_length_m <= 0.0:
            raise ValueError("leg lengths must be positive")
        if len(self.hip_locations_m) != 4:
            raise ValueError("controller needs four canonical hip locations")
        if self.disabled_leg is not None and self.disabled_leg not in LEG_ORDER:
            raise ValueError(f"disabled_leg must be one of {LEG_ORDER}")


def sensor_feedback_spec_for_robot(
    robot: str,
    *,
    frequency_hz: float = 2.0,
    swing_height_fraction: float = 0.15,
    velocity_feedback: float = 0.5,
    attitude_feedback: float = 0.25,
    disabled_leg: str | None = None,
    action_filter: DeploymentControllerSpec | None = None,
) -> SensorFeedbackControllerSpec:
    """Return a spec with approximate geometry for ``robot``; gains never change geometry."""

    geometry = {
        "go2": dict(
            hip_offset_y_m=0.095, thigh_length_m=0.213, calf_length_m=0.213,
            hip_locations_m=((0.193, .095, 0.), (0.193, -.095, 0.),
                             (-0.193, .095, 0.), (-0.193, -.095, 0.)),
        ),
        "anymal_c": dict(
            hip_offset_y_m=0.115, thigh_length_m=0.285, calf_length_m=0.285,
            hip_locations_m=((0.30, .115, 0.), (0.30, -.115, 0.),
                             (-0.30, .115, 0.), (-0.30, -.115, 0.)),
        ),
        "go1": dict(
            hip_offset_y_m=0.085, thigh_length_m=0.20, calf_length_m=0.20,
            hip_locations_m=((0.19, .085, 0.), (0.19, -.085, 0.),
                             (-0.19, .085, 0.), (-0.19, -.085, 0.)),
        ),
    }
    if robot not in geometry:
        raise ValueError(f"unsupported physics-controller robot {robot!r}")
    return SensorFeedbackControllerSpec(
        frequency_hz=frequency_hz,
        swing_height_fraction=swing_height_fraction,
        velocity_feedback=velocity_feedback,
        attitude_feedback=attitude_feedback,
        disabled_leg=disabled_leg,
        action_filter=action_filter or DeploymentControllerSpec(),
        **geometry[robot],
    )


def initial_sensor_feedback_state(*, jax_backend: bool = False):
    """Deterministic reset; diagonal offsets are controller state, not sim phase."""

    if jax_backend:
        import jax.numpy as xp
    else:
        xp = np
    return SensorFeedbackControllerState(
        gait_phase=xp.asarray((0.0, 0.5, 0.5, 0.0), dtype=xp.float32),
        previous_foot_positions=xp.zeros((4, 3), dtype=xp.float32),
        body_velocity_estimate=xp.zeros(3, dtype=xp.float32),
        previous_contacts=xp.zeros(4, dtype=xp.float32),
        initialized=xp.asarray(0.0, dtype=xp.float32),
    )


def _check_shapes(frame: SensorFrame) -> None:
    expected = {
        "command": (3,), "joint_positions": (12,), "joint_velocities": (12,),
        "projected_gravity": (3,), "angular_velocity": (3,),
        "estimated_contacts": (4,), "previous_action": (12,),
    }
    for name, shape in expected.items():
        if getattr(frame, name).shape != shape:
            raise ValueError(f"sensor frame {name} must have shape {shape}")


def _forward_kinematics(joints, spec: SensorFeedbackControllerSpec, xp):
    q = joints.reshape((4, 3))
    hip = q[:, 0]
    thigh = q[:, 1]
    calf = q[:, 2]
    x = (
        spec.thigh_length_m * xp.sin(thigh)
        + spec.calf_length_m * xp.sin(thigh + calf)
    )
    sagittal_z = -(
        spec.thigh_length_m * xp.cos(thigh)
        + spec.calf_length_m * xp.cos(thigh + calf)
    )
    sides = xp.asarray((1.0, -1.0, 1.0, -1.0), dtype=xp.float32)
    y = sides * spec.hip_offset_y_m + (-sagittal_z) * xp.sin(hip)
    z = sagittal_z * xp.cos(hip)
    return xp.stack((x, y, z), axis=-1)


def _inverse_kinematics(feet, spec: SensorFeedbackControllerSpec, xp):
    sides = xp.asarray((1.0, -1.0, 1.0, -1.0), dtype=xp.float32)
    lateral = feet[:, 1] - sides * spec.hip_offset_y_m
    hip = xp.arctan2(lateral, xp.maximum(-feet[:, 2], 1e-5))
    sagittal_z = -xp.sqrt(xp.maximum(feet[:, 2] ** 2 + lateral**2, 1e-8))
    distance2 = feet[:, 0] ** 2 + sagittal_z**2
    cosine_knee = xp.clip(
        (distance2 - spec.thigh_length_m**2 - spec.calf_length_m**2)
        / (2.0 * spec.thigh_length_m * spec.calf_length_m),
        -1.0,
        1.0,
    )
    calf = -xp.arccos(cosine_knee)
    thigh = xp.arctan2(feet[:, 0], -sagittal_z) - xp.arctan2(
        spec.calf_length_m * xp.sin(calf),
        spec.thigh_length_m + spec.calf_length_m * xp.cos(calf),
    )
    return xp.stack((hip, thigh, calf), axis=-1).reshape((12,))


def _sensor_feedback_step(frame, state, spec, xp, filter_fn):
    _check_shapes(frame)
    command = xp.asarray(frame.command, dtype=xp.float32)
    joints = xp.asarray(frame.joint_positions, dtype=xp.float32)
    gravity = xp.asarray(frame.projected_gravity, dtype=xp.float32)
    gyro = xp.asarray(frame.angular_velocity, dtype=xp.float32)
    contacts = (xp.asarray(frame.estimated_contacts) > 0.5).astype(xp.float32)
    dt = xp.asarray(frame.timestep_s, dtype=xp.float32)

    feet = _forward_kinematics(joints, spec, xp)
    foot_velocity = (feet - state.previous_foot_positions) / xp.maximum(dt, 1e-5)
    active_contacts = contacts
    if spec.disabled_leg is not None:
        disabled = LEG_ORDER.index(spec.disabled_leg)
        active_contacts = active_contacts.at[disabled].set(0.0) if xp is not np else active_contacts.copy()
        if xp is np:
            active_contacts[disabled] = 0.0
    count = xp.maximum(xp.sum(active_contacts), 1.0)
    stance_velocity = -xp.sum(foot_velocity * active_contacts[:, None], axis=0) / count
    measured_velocity = xp.where(
        xp.sum(active_contacts) > 0.0, stance_velocity, state.body_velocity_estimate
    )
    velocity_estimate = (
        spec.velocity_estimate_alpha * measured_velocity
        + (1.0 - spec.velocity_estimate_alpha) * state.body_velocity_estimate
    )
    initialized = state.initialized > 0.5
    velocity_estimate = xp.where(initialized, velocity_estimate, xp.zeros(3))

    phase = (state.gait_phase + spec.frequency_hz * dt) % 1.0
    rising_contact = (contacts > 0.5) & (state.previous_contacts <= 0.5)
    # Touchdown resets the phase to the start of stance, so timing comes from
    # observed contacts rather than a simulator clock or privileged gait phase.
    phase = xp.where(rising_contact, 0.0, phase)

    home_joints = xp.asarray(spec.action_filter.home_pose, dtype=xp.float32)
    home_feet = _forward_kinematics(home_joints, spec, xp)
    planar_command = command[:2]
    standing = (
        xp.linalg.norm(command)
        <= xp.asarray(spec.standing_command_threshold, dtype=xp.float32)
    )
    hip_locations = xp.asarray(spec.hip_locations_m, dtype=xp.float32)
    yaw_velocity = xp.stack(
        (-command[2] * hip_locations[:, 1], command[2] * hip_locations[:, 0]),
        axis=-1,
    )
    desired_velocity = planar_command[None, :] + yaw_velocity
    velocity_error = desired_velocity - velocity_estimate[:2][None, :]
    half_stance = 0.5 * spec.stance_fraction / spec.frequency_hz
    placement = half_stance * desired_velocity + spec.velocity_feedback * half_stance * velocity_error

    stance_progress = xp.clip(phase / spec.stance_fraction, 0.0, 1.0)
    swing_progress = xp.clip(
        (phase - spec.stance_fraction) / (1.0 - spec.stance_fraction), 0.0, 1.0
    )
    stance_xy = home_feet[:, :2] + placement * (1.0 - 2.0 * stance_progress[:, None])
    swing_xy = home_feet[:, :2] + placement * (-1.0 + 2.0 * swing_progress[:, None])
    in_stance = phase < spec.stance_fraction
    target_xy = xp.where(in_stance[:, None], stance_xy, swing_xy)
    swing_height = spec.swing_height_fraction * (
        spec.thigh_length_m + spec.calf_length_m
    )
    target_z = home_feet[:, 2] + xp.where(
        in_stance, 0.0, swing_height * xp.sin(xp.pi * swing_progress)
    )

    # Projected gravity and body gyro are deployable IMU signals. Move the feet
    # under the falling side and damp roll/pitch without any world-pose access.
    attitude_signal = gravity[:2] + spec.gyro_damping * gyro[:2]
    target_z = target_z + spec.attitude_feedback * (
        hip_locations[:, 0] * attitude_signal[1]
        - hip_locations[:, 1] * attitude_signal[0]
    )
    target_feet = xp.concatenate((target_xy, target_z[:, None]), axis=-1)
    target_feet = xp.where(standing, home_feet, target_feet)
    joint_targets = _inverse_kinematics(target_feet, spec, xp)
    if spec.disabled_leg is not None:
        start = LEG_ORDER.index(spec.disabled_leg) * 3
        mask = xp.arange(12)
        joint_targets = xp.where(
            (mask >= start) & (mask < start + 3), home_joints, joint_targets
        )

    half_ranges = xp.asarray(spec.action_filter.joint_half_ranges, dtype=xp.float32)
    signs = xp.asarray(spec.action_filter.joint_signs, dtype=xp.float32)
    raw_action = xp.clip(
        (joint_targets - home_joints) / xp.maximum(half_ranges, 1e-6) * signs,
        -1.0,
        1.0,
    )
    trace = filter_fn(
        raw_action, xp.asarray(frame.previous_action, dtype=xp.float32),
        spec.action_filter,
    )
    next_state = SensorFeedbackControllerState(
        gait_phase=phase,
        previous_foot_positions=feet,
        body_velocity_estimate=velocity_estimate,
        previous_contacts=contacts,
        initialized=xp.asarray(1.0, dtype=xp.float32),
    )
    return SensorFeedbackControllerOutput(
        normalized_action=trace["slew_limited_action"],
        joint_targets=trace["final_joint_target"],
        body_velocity_estimate=velocity_estimate,
        gait_phase=phase,
        state=next_state,
    )


def sensor_feedback_step(
    frame: SensorFrame,
    state: SensorFeedbackControllerState,
    spec: SensorFeedbackControllerSpec = SensorFeedbackControllerSpec(),
) -> SensorFeedbackControllerOutput:
    """NumPy reference implementation."""

    return _sensor_feedback_step(frame, state, spec, np, apply_action_filter)


def sensor_feedback_step_jax(
    frame: SensorFrame,
    state: SensorFeedbackControllerState,
    spec: SensorFeedbackControllerSpec = SensorFeedbackControllerSpec(),
) -> SensorFeedbackControllerOutput:
    """JAX implementation used by batched MJX evaluation."""

    import jax.numpy as jnp

    return _sensor_feedback_step(frame, state, spec, jnp, apply_action_filter_jax)


__all__ = [
    "LEG_ORDER", "SensorFeedbackControllerOutput", "SensorFeedbackControllerSpec",
    "SensorFeedbackControllerState", "SensorFrame", "initial_sensor_feedback_state",
    "sensor_feedback_spec_for_robot", "sensor_feedback_step", "sensor_feedback_step_jax",
]
