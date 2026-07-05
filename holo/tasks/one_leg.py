"""MuJoCo environment for one-leg foot-height control."""

import numpy as np

from holo.paths import GO1_MODEL_PATH
from holo.policies.joint_type_policy import JOINT_NAMES, JOINT_TYPES

try:
    import mujoco
except ModuleNotFoundError:  # pragma: no cover - exercised only without deps.
    mujoco = None


MODEL_PATH = GO1_MODEL_PATH

CONTROLLED_JOINT_NAMES = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
)
CONTROLLED_POLICY_INDICES = tuple(
    JOINT_NAMES.index(name) for name in CONTROLLED_JOINT_NAMES
)

OBSERVATION_NAMES = (
    "normalized_joint_position",
    "normalized_joint_velocity",
    "previous_action",
    "normalized_target_lift",
    "normalized_target_lift_velocity",
    "target_phase_cosine",
    "base_vx",
    "base_vy",
    "base_vz",
    "gravity_x",
    "gravity_y",
    "gravity_z",
)

ACTION_HALF_RANGE_BY_TYPE = {
    "HAA": 0.35,
    "HFE": 0.65,
    "KFE": 0.70,
}


class OneLegFootHeightEnv:
    """Front-left foot tracks world clearance with the trunk fixtured."""

    def __init__(
        self,
        control_decimation: int = 10,
        episode_seconds: float = 4.0,
        lift_height: float = 0.10,
        lift_frequency: float = 0.5,
        randomize_phase: bool = True,
        fixed_base: bool = True,
        seed: int = 0,
    ) -> None:
        if mujoco is None:
            raise ModuleNotFoundError("mujoco is required to instantiate this env")
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.control_decimation = control_decimation
        self.control_timestep = self.model.opt.timestep * control_decimation
        self.max_episode_steps = round(episode_seconds / self.control_timestep)
        self.lift_height = lift_height
        self.lift_frequency = lift_frequency
        self.randomize_phase = randomize_phase
        self.fixed_base = fixed_base
        self.rng = np.random.default_rng(seed)

        self.joint_ids = np.asarray(
            [
                mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    name,
                )
                for name in JOINT_NAMES
            ],
            dtype=int,
        )
        self.actuator_ids = np.asarray(
            [
                mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    name.removesuffix("_joint"),
                )
                for name in JOINT_NAMES
            ],
            dtype=int,
        )
        self.qpos_indices = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_indices = self.model.jnt_dofadr[self.joint_ids]
        self.controlled_actuator_ids = self.actuator_ids[
            list(CONTROLLED_POLICY_INDICES)
        ]
        self.home_controls = self.model.key_ctrl[0].copy()
        self.home_base_qpos = self.model.key_qpos[0, :7].copy()
        self.home_joint_positions = self.home_controls[self.actuator_ids]
        self.action_half_ranges = np.asarray(
            [
                ACTION_HALF_RANGE_BY_TYPE[joint_type]
                for joint_type in JOINT_TYPES
            ],
            dtype=np.float64,
        )

        for index, actuator_id in enumerate(self.actuator_ids):
            lower, upper = self.model.actuator_ctrlrange[actuator_id]
            home = self.home_joint_positions[index]
            half_range = self.action_half_ranges[index]
            if home - half_range < lower or home + half_range > upper:
                raise ValueError(
                    f"unsafe action range for {JOINT_NAMES[index]}"
                )

        self.trunk_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "trunk",
        )
        self.foot_site_ids = {
            leg: mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_SITE,
                leg,
            )
            for leg in ("FL", "FR", "RL", "RR")
        }
        self.foot_site_id = self.foot_site_ids["FL"]

        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self.nominal_foot_position = self.foot_position_world()
        self.nominal_support_heights = np.asarray(
            [
                self.data.site_xpos[self.foot_site_ids[leg], 2]
                for leg in ("FR", "RL", "RR")
            ],
            dtype=np.float64,
        )
        self.nominal_trunk_position = self.data.xpos[self.trunk_id].copy()

        self.observation_dimension = len(OBSERVATION_NAMES)
        self.observation_shape = (
            len(JOINT_NAMES),
            self.observation_dimension,
        )
        self.action_dimension = len(CONTROLLED_JOINT_NAMES)
        self.episode_step = 0
        self.phase_offset = 0.0
        self.previous_actions = np.zeros(len(JOINT_NAMES), dtype=np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        phase_offset: float | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.episode_step = 0
        self.previous_actions.fill(0.0)
        if phase_offset is not None:
            self.phase_offset = float(phase_offset)
        elif self.randomize_phase:
            self.phase_offset = float(self.rng.uniform(0.0, 2.0 * np.pi))
        else:
            self.phase_offset = 0.0

        self.data.ctrl[:] = self.home_controls
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), self._diagnostics(np.zeros(3))

    def step(
        self,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, float]]:
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (self.action_dimension,):
            raise ValueError(
                f"expected action shape {(self.action_dimension,)}, "
                f"received {actions.shape}"
            )
        actions = np.clip(actions, -1.0, 1.0)

        controls = self.home_controls.copy()
        for local_index, policy_index in enumerate(
            CONTROLLED_POLICY_INDICES
        ):
            actuator_id = self.actuator_ids[policy_index]
            lower, upper = self.model.actuator_ctrlrange[actuator_id]
            controls[actuator_id] = np.clip(
                self.home_joint_positions[policy_index]
                + self.action_half_ranges[policy_index]
                * actions[local_index],
                lower,
                upper,
            )
        self.data.ctrl[:] = controls

        for _ in range(self.control_decimation):
            mujoco.mj_step(self.model, self.data)
            if self.fixed_base:
                self.data.qpos[:7] = self.home_base_qpos
                self.data.qvel[:6] = 0.0
                mujoco.mj_forward(self.model, self.data)
        self.episode_step += 1

        diagnostics = self._diagnostics(actions)
        reward = (
            0.75 * diagnostics["height_reward"]
            + 0.20 * diagnostics["horizontal_reward"]
            + 0.05 * diagnostics["support_reward"]
            - diagnostics["smoothness_penalty"]
            - diagnostics["action_penalty"]
            - diagnostics["joint_velocity_penalty"]
        )

        gravity = self.gravity_in_trunk_frame()
        finite = (
            np.all(np.isfinite(self.data.qpos))
            and np.all(np.isfinite(self.data.qvel))
        )
        fallen = (
            self.data.xpos[self.trunk_id, 2] < 0.16
            or gravity[2] > -0.5
        )
        terminated = not finite or fallen
        truncated = self.episode_step >= self.max_episode_steps

        self.previous_actions.fill(0.0)
        self.previous_actions[
            list(CONTROLLED_POLICY_INDICES)
        ] = actions.astype(np.float32)

        diagnostics["reward"] = float(reward)
        diagnostics["terminated_by_fall"] = float(fallen)
        diagnostics["control_FL_HAA"] = float(
            controls[self.controlled_actuator_ids[0]]
        )
        diagnostics["control_FL_HFE"] = float(
            controls[self.controlled_actuator_ids[1]]
        )
        diagnostics["control_FL_KFE"] = float(
            controls[self.controlled_actuator_ids[2]]
        )
        return (
            self._observation(),
            float(reward),
            terminated,
            truncated,
            diagnostics,
        )

    def phase(self) -> float:
        return (
            self.phase_offset
            + 2.0
            * np.pi
            * self.lift_frequency
            * self.episode_step
            * self.control_timestep
        )

    def target_lift(self) -> float:
        return 0.5 * self.lift_height * (1.0 - np.cos(self.phase()))

    def target_lift_velocity(self) -> float:
        return (
            0.5
            * self.lift_height
            * 2.0
            * np.pi
            * self.lift_frequency
            * np.sin(self.phase())
        )

    def target_foot_position(self) -> np.ndarray:
        target = self.nominal_foot_position.copy()
        target[2] += self.target_lift()
        return target

    def foot_position_world(self) -> np.ndarray:
        return self.data.site_xpos[self.foot_site_id].copy()

    def gravity_in_trunk_frame(self) -> np.ndarray:
        rotation = self.data.xmat[self.trunk_id].reshape(3, 3)
        return rotation.T @ np.array([0.0, 0.0, -1.0])

    def base_linear_velocity(self) -> np.ndarray:
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.trunk_id,
            velocity,
            1,
        )
        return velocity[3:6]

    @staticmethod
    def reward_components(
        height_error: float,
        horizontal_error: float,
        support_height_error: float,
        gravity_xy_norm: float,
        trunk_position_error: float,
        actions: np.ndarray,
        previous_actions: np.ndarray,
        normalized_joint_velocities: np.ndarray,
    ) -> dict[str, float]:
        return {
            "height_reward": float(
                np.exp(-((height_error / 0.025) ** 2))
            ),
            "horizontal_reward": float(
                np.exp(-((horizontal_error / 0.04) ** 2))
            ),
            "support_reward": float(
                np.exp(-((support_height_error / 0.015) ** 2))
            ),
            "upright_reward": float(
                np.exp(-8.0 * gravity_xy_norm**2)
            ),
            "trunk_stability_reward": float(
                np.exp(-((trunk_position_error / 0.05) ** 2))
            ),
            "smoothness_penalty": float(
                0.005 * np.mean((actions - previous_actions) ** 2)
            ),
            "action_penalty": float(
                0.0005 * np.mean(actions**2)
            ),
            "joint_velocity_penalty": float(
                0.001 * np.mean(normalized_joint_velocities**2)
            ),
        }

    def _observation(self) -> np.ndarray:
        joint_positions = self.data.qpos[self.qpos_indices]
        joint_velocities = self.data.qvel[self.qvel_indices]
        normalized_positions = (
            joint_positions - self.home_joint_positions
        ) / self.action_half_ranges
        normalized_velocities = joint_velocities / 10.0

        maximum_lift_velocity = (
            self.lift_height * np.pi * self.lift_frequency
        )
        task_command = np.array(
            [
                self.target_lift() / self.lift_height,
                self.target_lift_velocity()
                / max(maximum_lift_velocity, 1e-8),
                np.cos(self.phase()),
            ],
            dtype=np.float64,
        )
        base_velocity = self.base_linear_velocity()
        gravity = self.gravity_in_trunk_frame()

        observations = np.zeros(self.observation_shape, dtype=np.float32)
        observations[:, 0] = normalized_positions
        observations[:, 1] = normalized_velocities
        observations[:, 2] = self.previous_actions
        observations[:, 3:6] = task_command
        observations[:, 6:9] = base_velocity
        observations[:, 9:12] = gravity
        return observations

    def _diagnostics(self, actions: np.ndarray) -> dict[str, float]:
        foot_position = self.foot_position_world()
        target_position = self.target_foot_position()
        error = target_position - foot_position
        gravity = self.gravity_in_trunk_frame()
        support_heights = np.asarray(
            [
                self.data.site_xpos[self.foot_site_ids[leg], 2]
                for leg in ("FR", "RL", "RR")
            ]
        )
        support_height_error = float(
            np.sqrt(
                np.mean(
                    (support_heights - self.nominal_support_heights) ** 2
                )
            )
        )
        trunk_position_error = float(
            np.linalg.norm(
                self.data.xpos[self.trunk_id]
                - self.nominal_trunk_position
            )
        )
        controlled_velocities = (
            self.data.qvel[
                self.qvel_indices[list(CONTROLLED_POLICY_INDICES)]
            ]
            / 10.0
        )
        previous_controlled_actions = self.previous_actions[
            list(CONTROLLED_POLICY_INDICES)
        ]
        components = self.reward_components(
            height_error=float(error[2]),
            horizontal_error=float(np.linalg.norm(error[:2])),
            support_height_error=support_height_error,
            gravity_xy_norm=float(np.linalg.norm(gravity[:2])),
            trunk_position_error=trunk_position_error,
            actions=np.asarray(actions),
            previous_actions=previous_controlled_actions,
            normalized_joint_velocities=controlled_velocities,
        )
        components.update(
            {
                "time": float(self.episode_step * self.control_timestep),
                "target_foot_x": float(target_position[0]),
                "target_foot_y": float(target_position[1]),
                "target_foot_z": float(target_position[2]),
                "foot_x": float(foot_position[0]),
                "foot_y": float(foot_position[1]),
                "foot_z": float(foot_position[2]),
                "height_error": abs(float(error[2])),
                "horizontal_error": float(np.linalg.norm(error[:2])),
                "support_height_error": support_height_error,
                "maximum_support_foot_height": float(
                    np.max(support_heights)
                ),
                "trunk_position_error": trunk_position_error,
                "trunk_height": float(self.data.xpos[self.trunk_id, 2]),
                "action_FL_HAA": float(actions[0]),
                "action_FL_HFE": float(actions[1]),
                "action_FL_KFE": float(actions[2]),
            }
        )
        return components
