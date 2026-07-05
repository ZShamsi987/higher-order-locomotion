"""Perturbed Go1 standing-balance environment."""

from dataclasses import dataclass

import numpy as np

from holo.paths import GO1_MODEL_PATH
from holo.policies.joint_type_policy import JOINT_NAMES, JOINT_TYPES

try:
    import mujoco
except ModuleNotFoundError:  # pragma: no cover - exercised only without deps.
    mujoco = None


MODEL_PATH = GO1_MODEL_PATH

OBSERVATION_NAMES = (
    "normalized_joint_position",
    "normalized_joint_velocity",
    "previous_action",
    "base_vx",
    "base_vy",
    "base_vz",
    "base_wx",
    "base_wy",
    "base_wz",
    "gravity_x",
    "gravity_y",
    "gravity_z",
)

ACTION_HALF_RANGE_BY_TYPE = {
    "HAA": 0.25,
    "HFE": 0.45,
    "KFE": 0.50,
}


@dataclass(frozen=True)
class StandingRewardConfig:
    upright_weight: float = 0.35
    height_weight: float = 0.20
    posture_weight: float = 0.15
    linear_stability_weight: float = 0.15
    angular_stability_weight: float = 0.15
    smoothness_penalty_weight: float = 0.003
    action_penalty_weight: float = 0.0005
    joint_velocity_penalty_weight: float = 0.0
    fall_penalty: float = 2.0
    upright_scale: float = 12.0
    height_scale: float = 80.0
    posture_scale: float = 2.0
    linear_speed_scale: float = 2.0
    angular_speed_scale: float = 1.5
    joint_velocity_scale: float = 0.5


DEFAULT_REWARD_CONFIG = StandingRewardConfig()
TUNED_REWARD_CONFIG = StandingRewardConfig(
    upright_weight=0.45,
    height_weight=0.15,
    posture_weight=0.15,
    linear_stability_weight=0.15,
    angular_stability_weight=0.10,
    smoothness_penalty_weight=0.0015,
    action_penalty_weight=0.00025,
    joint_velocity_penalty_weight=0.0005,
    fall_penalty=12.0,
    upright_scale=18.0,
    height_scale=100.0,
    posture_scale=2.5,
    linear_speed_scale=2.5,
    angular_speed_scale=2.0,
    joint_velocity_scale=0.5,
)


def reward_config_by_name(name: str) -> StandingRewardConfig:
    if name == "default":
        return DEFAULT_REWARD_CONFIG
    if name == "tuned":
        return TUNED_REWARD_CONFIG
    raise ValueError("reward variant must be 'default' or 'tuned'")


def quaternion_from_roll_pitch(roll: float, pitch: float) -> np.ndarray:
    """Return MuJoCo [w, x, y, z] quaternion with zero yaw."""
    half_roll = 0.5 * roll
    half_pitch = 0.5 * pitch
    return np.asarray(
        [
            np.cos(half_roll) * np.cos(half_pitch),
            np.sin(half_roll) * np.cos(half_pitch),
            np.cos(half_roll) * np.sin(half_pitch),
            -np.sin(half_roll) * np.sin(half_pitch),
        ],
        dtype=np.float64,
    )


class StandingBalanceEnv:
    """All 12 joints stabilize the Go1 under small random perturbations."""

    def __init__(
        self,
        control_decimation: int = 10,
        episode_seconds: float = 5.0,
        push_force: float = 125.0,
        push_duration: float = 0.10,
        randomize_perturbations: bool = True,
        reward_config: StandingRewardConfig = DEFAULT_REWARD_CONFIG,
        seed: int = 0,
    ) -> None:
        if mujoco is None:
            raise ModuleNotFoundError("mujoco is required to instantiate this env")
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.control_decimation = control_decimation
        self.control_timestep = self.model.opt.timestep * control_decimation
        self.max_episode_steps = round(episode_seconds / self.control_timestep)
        self.push_force = push_force
        self.push_steps = max(1, round(push_duration / self.control_timestep))
        self.randomize_perturbations = randomize_perturbations
        self.reward_config = reward_config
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
        self.home_controls = self.model.key_ctrl[0].copy()
        self.home_joint_positions = self.home_controls[self.actuator_ids]
        self.home_trunk_height = float(self.model.key_qpos[0, 2])
        self.action_half_ranges = np.asarray(
            [
                ACTION_HALF_RANGE_BY_TYPE[joint_type]
                for joint_type in JOINT_TYPES
            ],
            dtype=np.float64,
        )
        for policy_index, actuator_id in enumerate(self.actuator_ids):
            lower, upper = self.model.actuator_ctrlrange[actuator_id]
            home = self.home_joint_positions[policy_index]
            half_range = self.action_half_ranges[policy_index]
            if home - half_range < lower or home + half_range > upper:
                raise ValueError(
                    f"unsafe action range for {JOINT_NAMES[policy_index]}"
                )

        self.trunk_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "trunk",
        )
        self.observation_dimension = len(OBSERVATION_NAMES)
        self.observation_shape = (
            len(JOINT_NAMES),
            self.observation_dimension,
        )
        self.action_dimension = len(JOINT_NAMES)
        self.episode_step = 0
        self.previous_actions = np.zeros(12, dtype=np.float32)
        self.push_start_step = 0
        self.push_direction = np.zeros(2, dtype=np.float64)

    def reset(
        self,
        *,
        seed: int | None = None,
        push_angle: float | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.xfrc_applied.fill(0.0)
        self.episode_step = 0
        self.previous_actions.fill(0.0)

        if self.randomize_perturbations:
            roll = float(self.rng.uniform(-0.04, 0.04))
            pitch = float(self.rng.uniform(-0.04, 0.04))
            joint_noise = self.rng.uniform(-0.025, 0.025, size=12)
            self.data.qpos[self.qpos_indices] += joint_noise
            self.data.qpos[3:7] = quaternion_from_roll_pitch(roll, pitch)
            self.data.qvel[0:2] = self.rng.uniform(-0.12, 0.12, size=2)
            self.data.qvel[3:5] = self.rng.uniform(-0.18, 0.18, size=2)

        if push_angle is None:
            push_angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
        self.push_direction = np.asarray(
            [np.cos(push_angle), np.sin(push_angle)],
            dtype=np.float64,
        )
        earliest = round(1.0 / self.control_timestep)
        latest = round(2.5 / self.control_timestep)
        self.push_start_step = int(self.rng.integers(earliest, latest + 1))

        self.data.ctrl[:] = self.home_controls
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), self._diagnostics(np.zeros(12))

    def step(
        self,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, float]]:
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (12,):
            raise ValueError(
                f"expected action shape {(12,)}, received {actions.shape}"
            )
        actions = np.clip(actions, -1.0, 1.0)

        controls = self.home_controls.copy()
        for policy_index, actuator_id in enumerate(self.actuator_ids):
            lower, upper = self.model.actuator_ctrlrange[actuator_id]
            controls[actuator_id] = np.clip(
                self.home_joint_positions[policy_index]
                + self.action_half_ranges[policy_index]
                * actions[policy_index],
                lower,
                upper,
            )
        self.data.ctrl[:] = controls

        push_active = (
            self.push_start_step
            <= self.episode_step
            < self.push_start_step + self.push_steps
        )
        self.data.xfrc_applied.fill(0.0)
        if push_active:
            self.data.xfrc_applied[self.trunk_id, :2] = (
                self.push_force * self.push_direction
            )

        for _ in range(self.control_decimation):
            mujoco.mj_step(self.model, self.data)
        self.episode_step += 1

        diagnostics = self._diagnostics(actions)
        reward = self.reward_from_components(diagnostics, self.reward_config)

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
        if fallen:
            reward -= self.reward_config.fall_penalty

        self.previous_actions = actions.astype(np.float32)
        diagnostics["reward"] = float(reward)
        diagnostics["push_active"] = float(push_active)
        diagnostics["terminated_by_fall"] = float(fallen)
        return (
            self._observation(),
            float(reward),
            terminated,
            truncated,
            diagnostics,
        )

    def body_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.trunk_id,
            velocity,
            1,
        )
        return velocity[3:6], velocity[0:3]

    def gravity_in_trunk_frame(self) -> np.ndarray:
        rotation = self.data.xmat[self.trunk_id].reshape(3, 3)
        return rotation.T @ np.array([0.0, 0.0, -1.0])

    @staticmethod
    def reward_components(
        tilt_norm: float,
        height_error: float,
        posture_error: float,
        linear_speed: float,
        angular_speed: float,
        actions: np.ndarray,
        previous_actions: np.ndarray,
        normalized_joint_velocities: np.ndarray | None = None,
        config: StandingRewardConfig = DEFAULT_REWARD_CONFIG,
    ) -> dict[str, float]:
        if normalized_joint_velocities is None:
            normalized_joint_velocities = np.zeros_like(actions)
        return {
            "upright_reward": float(
                np.exp(-config.upright_scale * tilt_norm**2)
            ),
            "height_reward": float(
                np.exp(-config.height_scale * height_error**2)
            ),
            "posture_reward": float(
                np.exp(-config.posture_scale * posture_error**2)
            ),
            "linear_stability_reward": float(
                np.exp(-config.linear_speed_scale * linear_speed**2)
            ),
            "angular_stability_reward": float(
                np.exp(-config.angular_speed_scale * angular_speed**2)
            ),
            "smoothness_penalty": float(
                config.smoothness_penalty_weight
                * np.mean((actions - previous_actions) ** 2)
            ),
            "action_penalty": float(
                config.action_penalty_weight * np.mean(actions**2)
            ),
            "joint_velocity_penalty": float(
                config.joint_velocity_penalty_weight
                * np.mean(
                    (
                        normalized_joint_velocities
                        / max(config.joint_velocity_scale, 1e-8)
                    )
                    ** 2
                )
            ),
        }

    @staticmethod
    def reward_from_components(
        components: dict[str, float],
        config: StandingRewardConfig = DEFAULT_REWARD_CONFIG,
    ) -> float:
        return float(
            config.upright_weight * components["upright_reward"]
            + config.height_weight * components["height_reward"]
            + config.posture_weight * components["posture_reward"]
            + config.linear_stability_weight
            * components["linear_stability_reward"]
            + config.angular_stability_weight
            * components["angular_stability_reward"]
            - components["smoothness_penalty"]
            - components["action_penalty"]
            - components["joint_velocity_penalty"]
        )

    def _observation(self) -> np.ndarray:
        joint_positions = self.data.qpos[self.qpos_indices]
        joint_velocities = self.data.qvel[self.qvel_indices]
        normalized_positions = (
            joint_positions - self.home_joint_positions
        ) / self.action_half_ranges
        normalized_velocities = joint_velocities / 10.0
        linear_velocity, angular_velocity = self.body_velocity()
        gravity = self.gravity_in_trunk_frame()

        observations = np.zeros(self.observation_shape, dtype=np.float32)
        observations[:, 0] = normalized_positions
        observations[:, 1] = normalized_velocities
        observations[:, 2] = self.previous_actions
        observations[:, 3:6] = linear_velocity
        observations[:, 6:9] = angular_velocity / 3.0
        observations[:, 9:12] = gravity
        return observations

    def _diagnostics(self, actions: np.ndarray) -> dict[str, float]:
        gravity = self.gravity_in_trunk_frame()
        linear_velocity, angular_velocity = self.body_velocity()
        normalized_posture_error = (
            self.data.qpos[self.qpos_indices]
            - self.home_joint_positions
        ) / self.action_half_ranges
        normalized_joint_velocities = self.data.qvel[self.qvel_indices] / 10.0
        tilt_norm = float(np.linalg.norm(gravity[:2]))
        height = float(self.data.xpos[self.trunk_id, 2])
        components = self.reward_components(
            tilt_norm=tilt_norm,
            height_error=height - self.home_trunk_height,
            posture_error=float(
                np.sqrt(np.mean(normalized_posture_error**2))
            ),
            linear_speed=float(np.linalg.norm(linear_velocity)),
            angular_speed=float(np.linalg.norm(angular_velocity)),
            actions=np.asarray(actions),
            previous_actions=self.previous_actions,
            normalized_joint_velocities=normalized_joint_velocities,
            config=self.reward_config,
        )
        components.update(
            {
                "time": float(self.episode_step * self.control_timestep),
                "trunk_height": height,
                "tilt_norm": tilt_norm,
                "linear_speed": float(np.linalg.norm(linear_velocity)),
                "angular_speed": float(np.linalg.norm(angular_velocity)),
                "posture_error": float(
                    np.sqrt(np.mean(normalized_posture_error**2))
                ),
            }
        )
        return components
