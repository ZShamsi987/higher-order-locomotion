"""Observation contracts for hardware-readiness evaluation (privileged and noisy columns)."""

# These masks define what a policy may observe during deployment tests. The
# 14-column layout is kept fixed for older checkpoints; the 17-column layout adds
# IMU angular velocity so a clock-free policy can observe turning directly.

from __future__ import annotations

import numpy as np


PRIVILEGED_COLUMNS = {"primitive": (3, 4, 5)}

NOISY_SENSOR_COLUMNS = {"primitive": (0, 1, 3, 4, 5, 6, 7, 8)}

# The gait task appends the commanded gait coordinate (trot, pace, bound)
# to whichever velocity layout it is built on. The command is neither privileged
# nor noisy: it is an operator input, available identically in simulation and on
# hardware, so it is never masked and never has sensor noise added to it.
GAIT_COMMAND_COLUMNS = 3


def _velocity_columns(observation_dimension: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return privileged and noisy columns for each supported velocity layout.

    The 14-column contract is retained exactly for checkpoint compatibility.
    The 17-column contract inserts measured body angular velocity
    before gravity, while body linear velocity remains privileged.
    """
    if observation_dimension == 14:
        return (6, 7, 8), (0, 1, 6, 7, 8, 9, 10, 11)
    if observation_dimension in {17, 18}:
        # column 15 in the 18-column layout is an estimated binary contact and
        # is degraded with dropout rather than additive Gaussian noise.
        return (6, 7, 8), (0, 1, 6, 7, 8, 9, 10, 11, 12, 13, 14)
    if observation_dimension == 21:
        # gyro, normalized specific force, and gravity are all IMU-derived.
        return (6, 7, 8), (
            0,
            1,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
        )
    # The obstacle course appends either the 11-ray planar fan or the fan plus 15
    # height samples to one of the frames above. Exteroception is deployable and
    # noisy, while the leading columns keep their original meanings.
    for exteroception_columns in (11, 26):
        base_dimension = observation_dimension - exteroception_columns
        if base_dimension in {14, 17, 18, 21}:
            privileged, noisy = _velocity_columns(base_dimension)
            return privileged, (*noisy, *range(base_dimension, observation_dimension))
    raise ValueError(
        "velocity observation_dimension must be 14 (legacy), 17 "
        f"(angular-velocity), 18 (angular-velocity + contact), or 21 "
        f"(gyro + acceleration + contact), optionally plus 11/26 course "
        f"exteroception columns, got {observation_dimension}"
    )


def _task_columns(
    task: str, observation_dimension: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Resolve privileged and noisy columns for one task's frame layout.

    The gait frame is a velocity frame with the commanded gait coordinate
    appended, so it inherits the velocity contract on its leading columns and
    leaves the trailing command columns both unprivileged and noise-free.
    """
    if task == "velocity":
        return _velocity_columns(observation_dimension)
    if task == "gait":
        return _velocity_columns(observation_dimension - GAIT_COMMAND_COLUMNS)
    return PRIVILEGED_COLUMNS[task], NOISY_SENSOR_COLUMNS[task]


def observation_mask(task: str, observation_dimension: int, mode: str) -> np.ndarray:
    """Return a per-joint mask for full or real-robot-available observations."""
    if task not in {"velocity", "gait", *PRIVILEGED_COLUMNS}:
        raise ValueError(f"unknown task {task!r}")
    if mode not in {"full", "real"}:
        raise ValueError("mode must be 'full' or 'real'")
    mask = np.ones(observation_dimension, dtype=np.float32)
    privileged = _task_columns(task, observation_dimension)[0]
    if mode == "real":
        mask[np.asarray(privileged)] = 0.0
    return mask


def sensor_noise_mask(task: str, observation_dimension: int) -> np.ndarray:
    """Mask measured state while leaving commands and controller state exact."""
    if task not in {"velocity", "gait", *NOISY_SENSOR_COLUMNS}:
        raise ValueError(f"unknown task {task!r}")
    mask = np.zeros(observation_dimension, dtype=np.float32)
    noisy = _task_columns(task, observation_dimension)[1]
    mask[np.asarray(noisy)] = 1.0
    return mask
