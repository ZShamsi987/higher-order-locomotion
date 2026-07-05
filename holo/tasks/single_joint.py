"""MuJoCo environment for single-joint tracking."""

import numpy as np

from holo.paths import GO1_MODEL_PATH

try:
    import mujoco
except ModuleNotFoundError:  # pragma: no cover - exercised only without deps.
    mujoco = None

MODEL_PATH = GO1_MODEL_PATH

OBSERVATION_NAMES = (
    "normalized_joint_position",
    "normalized_joint_velocity",
    "normalized_target_position",
    "normalized_tracking_error",
    "previous_action",
    "phase_sine",
    "phase_cosine",
)


class SingleJointTrackingEnv:
    """MuJoCo task where one Go1 knee tracks a sinusoidal position target."""

    def __init__(
        self,
        joint_name: str = "FL_calf_joint",
        control_decimation: int = 10,
        episode_seconds: float = 4.0,
        target_amplitude: float = 0.35,
        target_frequency: float = 0.5,
        action_half_range: float = 0.55,
        randomize_phase: bool = True,
        seed: int = 0,
    ) -> None:
        if mujoco is None:
            raise ModuleNotFoundError("mujoco is required to instantiate this env")
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.joint_name = joint_name
        self.actuator_name = joint_name.removesuffix("_joint")
        self.control_decimation = control_decimation
        self.control_timestep = self.model.opt.timestep * control_decimation
        self.max_episode_steps = round(episode_seconds / self.control_timestep)
        self.target_amplitude = target_amplitude
        self.target_frequency = target_frequency
        self.action_half_range = action_half_range
        self.randomize_phase = randomize_phase
        self.rng = np.random.default_rng(seed)

        self.joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name,
        )
        self.actuator_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            self.actuator_name,
        )
        if self.joint_id < 0 or self.actuator_id < 0:
            raise ValueError(f"unknown controlled joint {joint_name!r}")

        self.qpos_index = self.model.jnt_qposadr[self.joint_id]
        self.qvel_index = self.model.jnt_dofadr[self.joint_id]
        self.control_lower, self.control_upper = (
            self.model.actuator_ctrlrange[self.actuator_id]
        )
        self.home_controls = self.model.key_ctrl[0].copy()
        self.home_position = float(self.home_controls[self.actuator_id])

        safe_lower = self.home_position - action_half_range
        safe_upper = self.home_position + action_half_range
        if safe_lower < self.control_lower or safe_upper > self.control_upper:
            raise ValueError(
                "action_half_range extends beyond the actuator control range"
            )
        if target_amplitude > action_half_range:
            raise ValueError(
                "target_amplitude must not exceed action_half_range"
            )

        self.observation_dimension = len(OBSERVATION_NAMES)
        self.action_dimension = 1
        self.episode_step = 0
        self.phase_offset = 0.0
        self.previous_action = 0.0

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
        self.previous_action = 0.0

        if phase_offset is not None:
            self.phase_offset = float(phase_offset)
        elif self.randomize_phase:
            self.phase_offset = float(self.rng.uniform(0.0, 2.0 * np.pi))
        else:
            self.phase_offset = 0.0

        # Begin at the requested trajectory point rather than injecting an
        # artificial reset error.
        initial_target = self.target_position()
        self.data.qpos[self.qpos_index] = initial_target
        self.data.ctrl[:] = self.home_controls
        self.data.ctrl[self.actuator_id] = initial_target
        mujoco.mj_forward(self.model, self.data)

        info = self._diagnostics(action=0.0)
        return self._observation(), info

    def step(
        self,
        action: float | np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, float]]:
        scalar_action = float(np.asarray(action).reshape(-1)[0])
        scalar_action = float(np.clip(scalar_action, -1.0, 1.0))
        commanded_position = self.action_to_position(scalar_action)

        self.data.ctrl[:] = self.home_controls
        self.data.ctrl[self.actuator_id] = commanded_position
        for _ in range(self.control_decimation):
            mujoco.mj_step(self.model, self.data)

        self.episode_step += 1
        diagnostics = self._diagnostics(scalar_action)
        reward = (
            diagnostics["tracking_reward"]
            - diagnostics["smoothness_penalty"]
            - diagnostics["velocity_penalty"]
            - diagnostics["action_penalty"]
        )

        terminated = not (
            np.all(np.isfinite(self.data.qpos))
            and np.all(np.isfinite(self.data.qvel))
        )
        truncated = self.episode_step >= self.max_episode_steps
        self.previous_action = scalar_action

        diagnostics["reward"] = float(reward)
        diagnostics["commanded_position"] = commanded_position
        return (
            self._observation(),
            float(reward),
            terminated,
            truncated,
            diagnostics,
        )

    def phase(self) -> float:
        elapsed = self.episode_step * self.control_timestep
        return (
            self.phase_offset
            + 2.0 * np.pi * self.target_frequency * elapsed
        )

    def target_position(self) -> float:
        return (
            self.home_position
            + self.target_amplitude * np.sin(self.phase())
        )

    def target_velocity(self) -> float:
        return (
            self.target_amplitude
            * 2.0
            * np.pi
            * self.target_frequency
            * np.cos(self.phase())
        )

    def action_to_position(self, action: float) -> float:
        target = self.home_position + self.action_half_range * action
        return float(np.clip(target, self.control_lower, self.control_upper))

    @staticmethod
    def reward_components(
        normalized_error: float,
        normalized_velocity: float,
        action: float,
        previous_action: float,
    ) -> dict[str, float]:
        return {
            "tracking_reward": float(np.exp(-4.0 * normalized_error**2)),
            "smoothness_penalty": float(
                0.01 * (action - previous_action) ** 2
            ),
            "velocity_penalty": float(
                0.001 * normalized_velocity**2
            ),
            "action_penalty": float(0.0005 * action**2),
        }

    def _observation(self) -> np.ndarray:
        joint_position = float(self.data.qpos[self.qpos_index])
        joint_velocity = float(self.data.qvel[self.qvel_index])
        target = self.target_position()
        phase = self.phase()

        return np.asarray(
            [
                (joint_position - self.home_position)
                / self.action_half_range,
                joint_velocity / 10.0,
                (target - self.home_position) / self.action_half_range,
                (target - joint_position) / self.target_amplitude,
                self.previous_action,
                np.sin(phase),
                np.cos(phase),
            ],
            dtype=np.float32,
        )

    def _diagnostics(self, action: float) -> dict[str, float]:
        joint_position = float(self.data.qpos[self.qpos_index])
        joint_velocity = float(self.data.qvel[self.qvel_index])
        target = self.target_position()
        normalized_error = (
            target - joint_position
        ) / self.target_amplitude
        normalized_velocity = joint_velocity / 10.0

        diagnostics = self.reward_components(
            normalized_error,
            normalized_velocity,
            action,
            self.previous_action,
        )
        diagnostics.update(
            {
                "time": float(
                    self.episode_step * self.control_timestep
                ),
                "joint_position": joint_position,
                "joint_velocity": joint_velocity,
                "target_position": target,
                "target_velocity": self.target_velocity(),
                "tracking_error": abs(target - joint_position),
                "normalized_tracking_error": abs(normalized_error),
                "action": action,
            }
        )
        return diagnostics
