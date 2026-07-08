"""CPU velocity-tracking environment conditioned on a motion primitive.

Instead of a numeric velocity command, the policy receives a discrete primitive
(a behaviour class) plus a continuous intensity, so it must read the primitive
to know what to do; sweeping the primitive id at a fixed intensity produces
different gaits. The one-hot enters the shared encoder, whose input projection
learns one embedding z_p per primitive that every joint agent conditions on.
The tracking target is a deterministic function of (primitive, intensity) and
is hidden from the observation. The main primitive controller is trained and
evaluated with the MJX environment; this CPU class is kept for controlled
sweeps and the diagnostic viewer.
"""

from __future__ import annotations

import numpy as np

from holo.policies.structured_primitive import (
    StructuredPrimitiveFieldSpec,
    append_structured_primitive_field,
)
from holo.tasks.velocity import VelocityTrackingEnv

# Each behaviour class maps intensity in [0, 1] to a body-frame command.
PRIMITIVE_NAMES = ("stand", "walk_forward", "turn_left", "turn_right")


def primitive_command(primitive_id: int, intensity: float) -> np.ndarray:
    if primitive_id == 0:  # stand
        return np.array([0.0, 0.0, 0.0])
    if primitive_id == 1:  # walk forward
        return np.array([0.25 + 0.65 * intensity, 0.0, 0.0])
    if primitive_id == 2:  # turn left (small forward + positive yaw)
        return np.array([0.15 * intensity, 0.0, 0.25 + 0.45 * intensity])
    if primitive_id == 3:  # turn right
        return np.array([0.15 * intensity, 0.0, -(0.25 + 0.45 * intensity)])
    raise ValueError(f"unknown primitive id {primitive_id}")


class PrimitiveVelocityEnv(VelocityTrackingEnv):
    """Velocity tracking driven by a discrete primitive plus an intensity."""

    def __init__(
        self,
        number_of_primitives: int = len(PRIMITIVE_NAMES),
        structured_primitive_field: StructuredPrimitiveFieldSpec | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.number_of_primitives = number_of_primitives
        self.structured_primitive_field = structured_primitive_field
        if (
            structured_primitive_field is not None
            and structured_primitive_field.number_of_primitives != number_of_primitives
        ):
            raise ValueError("structured field primitive count differs from primitive")
        # Observation: 9 proprioceptive/base features plus the gait-phase clock,
        # then the one-hot primitive and intensity. The 3 numeric command
        # features are dropped.
        self.base_feature_count = 11
        field_dimension = (
            0 if structured_primitive_field is None
            else structured_primitive_field.field_dimension
        )
        self.observation_dimension = self.base_feature_count + number_of_primitives + 1 + field_dimension
        self.observation_shape = (12, self.observation_dimension)
        self.primitive_id = 0
        self.intensity = 1.0

    def reset(self, *, seed=None, command=None, primitive_id=None, intensity=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if primitive_id is None:
            primitive_id = int(self.rng.integers(0, self.number_of_primitives))
        if intensity is None:
            intensity = float(self.rng.uniform(0.4, 1.0))
        self.primitive_id = primitive_id
        self.intensity = intensity
        forced_command = primitive_command(primitive_id, intensity)
        return super().reset(seed=None, command=forced_command)

    def _observation(self) -> np.ndarray:
        joint_positions = self.data.qpos[self.qpos_indices]
        joint_velocities = self.data.qvel[self.qvel_indices]
        normalized_positions = (
            joint_positions - self.home_joint_positions
        ) / self.action_half_ranges
        normalized_velocities = joint_velocities / 12.0
        linear_velocity, _ = self.body_velocity()
        gravity = self.gravity_in_trunk_frame()

        observations = np.zeros(self.observation_shape, dtype=np.float32)
        observations[:, 0] = normalized_positions
        observations[:, 1] = normalized_velocities
        observations[:, 2] = self.previous_actions
        observations[:, 3] = linear_velocity[0]
        observations[:, 4] = linear_velocity[1]
        observations[:, 5] = linear_velocity[2]
        observations[:, 6:9] = gravity
        observations[:, 9] = np.sin(self.gait_phase)
        observations[:, 10] = np.cos(self.gait_phase)
        observations[:, self.base_feature_count + self.primitive_id] = 1.0
        observations[:, self.base_feature_count + self.number_of_primitives] = (
            self.intensity
        )
        if self.structured_primitive_field is not None:
            observations = append_structured_primitive_field(
                observations,
                self.primitive_id,
                self.intensity,
                self.structured_primitive_field,
            )
        return observations
