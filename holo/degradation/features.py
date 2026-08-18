"""Reshape a flat quadruped observation into per-joint features on the complex.

The structured actors consume a joint feature matrix ``X_t`` of shape ``(12, 20)``,
one row per actuated joint, so a network can place a signal on a specific 0-cell
rather than at an offset in a flat vector. The flat observation is laid out as::

    [ 0: 3)  base linear velocity        (body frame)
    [ 3: 6)  base angular velocity       (body frame, from the gyro)
    [ 6: 9)  projected gravity           (which way is down, in body frame)
    [ 9:12)  velocity command            (forward, lateral, yaw rate)
    [12:24)  joint positions             q,        one per joint
    [24:36)  joint velocities            q_dot,    one per joint
    [36:48)  previous actions            a_{t-1},  one per joint

The first 12 entries are shared by every joint. Each row of ``X_t`` is::

    [ 0: 9)  shared base state           (linear vel, angular vel, gravity)
    [ 9:12)  shared velocity command
    [12:15)  this joint's q, q_dot, a_{t-1}
    [15:20)  static identity descriptors (front/left indicators, joint-type one-hot)

The static descriptors come from
:func:`holo.degradation.go1_complex.static_joint_descriptors`; without them a
weight-shared per-joint network could not tell a front-left knee from a
rear-right hip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from holo.degradation.go1_complex import NUMBER_OF_JOINTS, static_joint_descriptors

# ---------------------------------------------------------------------------
# Flat-observation slice boundaries. Defined as module constants rather than
# inline magic numbers so a layout change is a single edit and so tests can
# assert against the same names the code uses.
# ---------------------------------------------------------------------------
BASE_LINEAR_VELOCITY_SLICE = slice(0, 3)
BASE_ANGULAR_VELOCITY_SLICE = slice(3, 6)
PROJECTED_GRAVITY_SLICE = slice(6, 9)
VELOCITY_COMMAND_SLICE = slice(9, 12)
JOINT_POSITION_SLICE = slice(12, 24)
JOINT_VELOCITY_SLICE = slice(24, 36)
PREVIOUS_ACTION_SLICE = slice(36, 48)

OBSERVATION_DIMENSION = 48
SHARED_FEATURE_DIMENSION = 12  # base state (9) + command (3)
PER_JOINT_DYNAMIC_DIMENSION = 3  # q, q_dot, previous action
STATIC_DESCRIPTOR_DIMENSION = 5  # front/left indicators + joint-type one-hot
JOINT_FEATURE_DIMENSION = (
    SHARED_FEATURE_DIMENSION + PER_JOINT_DYNAMIC_DIMENSION + STATIC_DESCRIPTOR_DIMENSION
)  # 20

# Human-readable names, one per column of a joint feature row. Used by
# diagnostics and by feature-attribution plots so a column index never has to be
# decoded by hand.
JOINT_FEATURE_NAMES: tuple[str, ...] = (
    "base_linear_velocity_x",
    "base_linear_velocity_y",
    "base_linear_velocity_z",
    "base_angular_velocity_x",
    "base_angular_velocity_y",
    "base_angular_velocity_z",
    "projected_gravity_x",
    "projected_gravity_y",
    "projected_gravity_z",
    "command_forward_velocity",
    "command_lateral_velocity",
    "command_yaw_rate",
    "joint_position",
    "joint_velocity",
    "previous_action",
    "is_front_leg",
    "is_left_leg",
    "is_hip_abduction",
    "is_hip_flexion",
    "is_knee_flexion",
)


@dataclass(frozen=True)
class ObservationLayout:
    """Declares the flat observation contract so it can be asserted and hashed.

    Stored with a checkpoint so evaluation can detect a policy trained against a
    different observation order. Such drift is otherwise hard to spot, because
    the network keeps producing plausible-looking actions.
    """

    observation_dimension: int = OBSERVATION_DIMENSION
    number_of_joints: int = NUMBER_OF_JOINTS
    joint_feature_dimension: int = JOINT_FEATURE_DIMENSION
    feature_names: tuple[str, ...] = JOINT_FEATURE_NAMES

    def validate(self) -> None:
        """Check the declared sizes are mutually consistent."""
        if self.observation_dimension != OBSERVATION_DIMENSION:
            raise ValueError(
                f"observation dimension {self.observation_dimension} != {OBSERVATION_DIMENSION}"
            )
        if len(self.feature_names) != self.joint_feature_dimension:
            raise ValueError(
                f"{len(self.feature_names)} feature names for "
                f"{self.joint_feature_dimension} feature columns"
            )


def _as_batched(observation: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return ``(batched_observation, was_unbatched)``.

    Accepting both a single observation and a batch keeps call sites simple; the
    flag lets :func:`build_joint_features` restore the caller's rank on return.
    """
    if observation.dim() == 1:
        return observation.unsqueeze(0), True
    if observation.dim() == 2:
        return observation, False
    raise ValueError(
        f"expected observation of rank 1 or 2, received rank {observation.dim()}"
    )


def build_joint_features(observation: torch.Tensor) -> torch.Tensor:
    """Convert a flat observation into the per-joint feature matrix.

    Parameters
    ----------
    observation:
        Shape ``(48,)`` or ``(batch, 48)``.

    Returns
    -------
    torch.Tensor
        Shape ``(12, 20)`` or ``(batch, 12, 20)``, matching the input rank.

    Notes
    -----
    The shared block is broadcast rather than copied per joint where possible,
    and the static descriptors are expanded from a single cached array. Both
    avoid allocating twelve near-identical rows on every forward pass, which
    matters because this runs inside the environment step loop.
    """
    batched, was_unbatched = _as_batched(observation)
    if batched.shape[-1] != OBSERVATION_DIMENSION:
        raise ValueError(
            f"expected {OBSERVATION_DIMENSION} observation features, "
            f"received {batched.shape[-1]}"
        )

    batch_size = batched.shape[0]
    device = batched.device
    dtype = batched.dtype

    # --- shared block: identical for all twelve joints ----------------------
    shared = torch.cat(
        (
            batched[:, BASE_LINEAR_VELOCITY_SLICE],
            batched[:, BASE_ANGULAR_VELOCITY_SLICE],
            batched[:, PROJECTED_GRAVITY_SLICE],
            batched[:, VELOCITY_COMMAND_SLICE],
        ),
        dim=-1,
    )  # (batch, 12)
    shared_per_joint = shared.unsqueeze(1).expand(batch_size, NUMBER_OF_JOINTS, -1)

    # --- per-joint dynamic block -------------------------------------------
    # Stacking on the last axis yields (batch, 12, 3) with columns ordered
    # (position, velocity, previous action), matching JOINT_FEATURE_NAMES.
    dynamic = torch.stack(
        (
            batched[:, JOINT_POSITION_SLICE],
            batched[:, JOINT_VELOCITY_SLICE],
            batched[:, PREVIOUS_ACTION_SLICE],
        ),
        dim=-1,
    )  # (batch, 12, 3)

    # --- static identity block ---------------------------------------------
    # ``static_joint_descriptors`` returns a read-only shared array; copy before
    # handing it to torch, which cannot wrap a non-writable buffer safely.
    descriptors = torch.as_tensor(
        np.array(static_joint_descriptors(), copy=True), device=device, dtype=dtype
    )
    static_per_batch = descriptors.unsqueeze(0).expand(batch_size, -1, -1)

    features = torch.cat((shared_per_joint, dynamic, static_per_batch), dim=-1)

    if features.shape[-1] != JOINT_FEATURE_DIMENSION:
        raise AssertionError(
            f"assembled {features.shape[-1]} features, expected {JOINT_FEATURE_DIMENSION}"
        )

    return features.squeeze(0) if was_unbatched else features


def flatten_joint_features(joint_features: torch.Tensor) -> torch.Tensor:
    """Flatten ``(..., 12, 20)`` back to ``(..., 240)``.

    For diagnostics that treat the feature matrix as a single design row.
    """
    return joint_features.reshape(*joint_features.shape[:-2], -1)


def describe_feature_columns() -> str:
    """Return a numbered listing of the joint feature columns."""
    return "\n".join(
        f"  [{index:2d}] {name}" for index, name in enumerate(JOINT_FEATURE_NAMES)
    )


__all__ = [
    "JOINT_FEATURE_DIMENSION",
    "JOINT_FEATURE_NAMES",
    "OBSERVATION_DIMENSION",
    "ObservationLayout",
    "build_joint_features",
    "describe_feature_columns",
    "flatten_joint_features",
]
