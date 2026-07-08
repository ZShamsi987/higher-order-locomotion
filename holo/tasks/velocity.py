"""Legacy CPU flat-ground velocity-tracking environment.

The full free-floating Go1 learns to track a commanded body-frame velocity on flat
ground. The per-joint observation matches the 12-feature input of the GNN and
Hodge encoders (plus two gait-phase columns), so every encoder plugs in unchanged:

    joint_position, joint_velocity, previous_action,
    command_vx, command_vy, command_yaw_rate,
    base_vx, base_vy, base_vz, gravity_x, gravity_y, gravity_z

Actions are normalized joint-position offsets around the home posture, scaled by
a per-joint-type half range and clipped to the actuator limits, so a random
policy is always safe. Rewards cover velocity tracking, upright posture, height,
low torque, action smoothness, foot clearance / air time, and a no-fall alive
bonus. This task keeps the original CPU sweep's gait prior and phase clock; the
cold-start walking results come from ``holo.sim.mjx_velocity_env`` with both
mechanisms disabled, not from this task.
"""

# This CPU environment is the readable reference for the original Go1 task.
# Reward components stay explicit so they can be compared term by term with the
# MJX environment without mixing the two environments' observation or
# provenance contracts.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from holo.paths import GO1_MODEL_PATH
from holo.policies.joint_type_policy import JOINT_NAMES, JOINT_TYPES, LEGS
from holo.sim.domain_randomization import actuator_force_limits_from_range
from holo.sim.robot_model import get_simulation_robot
from holo.sim.terrain import (
    TERRAIN_HEIGHT_CONTRACT,
    slope_normal,
    slope_quaternion,
    terrain_aligned_root_qpos,
)
from holo.sim.payload import apply_lumped_payload, payload_offset_xyz
from holo.tasks.reward_profiles import (
    CHALLENGE_REWARD_PROFILE,
    FULL_REWARD_PROFILE,
    SIMPLE_REWARD_PROFILE,
    SIMPLE_TWIST_ERROR_SCALES,
    challenge_reward_from_components,
    simple_reward_from_components,
)

try:
    import mujoco
except ModuleNotFoundError:  # pragma: no cover - exercised only without deps.
    mujoco = None


MODEL_PATH = GO1_MODEL_PATH

# Upper bound on unbounded quadratic cost terms, shared by the NumPy task and
# the MJX environment so the two backends cannot drift apart.
COST_CLIP = 10_000.0

OBSERVATION_NAMES = (
    "normalized_joint_position",
    "normalized_joint_velocity",
    "previous_action",
    "command_vx",
    "command_vy",
    "command_yaw_rate",
    "base_vx",
    "base_vy",
    "base_vz",
    "gravity_x",
    "gravity_y",
    "gravity_z",
    # This CPU task feeds a shared gait clock for sample efficiency. The MJX
    # cold-start configuration keeps the equivalent columns at zero.
    "gait_phase_sin",
    "gait_phase_cos",
)

GAIT_FREQUENCY_HZ = 1.5

# Foot geoms in policy leg order: FL, FR, RL, RR.
FOOT_GEOM_NAMES = tuple(LEGS)

ACTION_HALF_RANGE_BY_TYPE = {
    "HAA": 0.30,
    "HFE": 0.55,
    "KFE": 0.60,
}


@dataclass(frozen=True)
class VelocityCommandRange:
    forward_min: float = 0.3
    forward_max: float = 0.7
    lateral_max: float = 0.0
    yaw_rate_max: float = 0.0
    zero_command_probability: float = 0.0
    # Order: forward_only, turn_in_place, arc, blended_twist. The default is
    # blended-only; the obstacle course supplies its own fixed mixture.
    command_mode_weights: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class VelocityRewardConfig:
    # The simple profile (``baseline_simple_v1``) is an optional alternative;
    # the default full profile keeps its reward path numerically unchanged.
    reward_profile: str = FULL_REWARD_PROFILE
    # Reward the complete commanded body velocity. ``forward_progress_weight``
    # keeps its name for config compatibility but weights progress along the
    # commanded planar direction (vx and vy), not x-axis motion alone.
    linear_tracking_weight: float = 1.0
    forward_progress_weight: float = 2.0
    yaw_tracking_weight: float = 0.8
    yaw_progress_weight: float = 1.0
    # Directly penalize body yaw rate. Unlike the bounded tracking reward, this
    # supplies a strong local gradient toward straight-ahead motion.
    yaw_rate_penalty_weight: float = 0.0
    upright_weight: float = 0.15
    height_weight: float = 0.10
    air_time_weight: float = 0.10
    alive_weight: float = 0.05
    torque_penalty_weight: float = 0.00020
    action_rate_penalty_weight: float = 0.006
    joint_velocity_penalty_weight: float = 0.0003
    vertical_velocity_penalty_weight: float = 0.08
    foot_slip_penalty_weight: float = 0.0
    actuator_saturation_penalty_weight: float = 0.0
    support_quality_weight: float = 0.0
    synchronized_contact_penalty_weight: float = 0.0
    body_angular_velocity_penalty_weight: float = 0.0
    posture_penalty_weight: float = 0.0
    obstacle_contact_penalty_weight: float = 0.0
    fall_penalty: float = 8.0

    linear_tracking_scale: float = 4.0
    yaw_tracking_scale: float = 4.0
    upright_scale: float = 8.0
    height_scale: float = 40.0
    target_air_time: float = 0.25
    # Swing-foot clearance. No other term reads foot height, so without it
    # nothing rewards lifting the feet over an obstacle.
    foot_clearance_weight: float = 0.0
    target_foot_clearance_m: float = 0.20
    # Minimum feet in contact for clearance to pay at all. Without it the term
    # is maximised by lifting all four feet at once, which rewards bounding
    # rather than stepping.
    clearance_minimum_support_feet: float = 2.0


DEFAULT_COMMAND_RANGE = VelocityCommandRange()
DEFAULT_REWARD_CONFIG = VelocityRewardConfig()


class VelocityTrackingEnv:
    """Single free-floating Go1 velocity-tracking environment."""

    def __init__(
        self,
        control_decimation: int = 10,
        episode_seconds: float = 8.0,
        command_range: VelocityCommandRange = DEFAULT_COMMAND_RANGE,
        reward_config: VelocityRewardConfig = DEFAULT_REWARD_CONFIG,
        push_force: float = 0.0,
        randomize_initial_state: bool = True,
        seed: int = 0,
        # Diagnostic perturbation hooks. Payload and slope results are produced
        # with the MJX environment, not this task.
        friction_scale: float = 1.0,
        added_payload_kg: float = 0.0,
        payload_placement: str = "symmetric",
        motor_strength_scale: float = 1.0,
        disabled_joint_index: int | None = None,
        action_latency_steps: int = 0,
        observation_noise_std: float = 0.0,
        gravity_scale: float = 1.0,
        slope_degrees: float = 0.0,
        use_gait_prior: bool = True,
        gait_prior_thigh_amplitude: float = 0.18,
        gait_prior_calf_amplitude: float = 0.45,
        terminate_on_fall: bool = True,
    ) -> None:
        if mujoco is None:
            raise ModuleNotFoundError("mujoco is required to instantiate this env")
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.control_decimation = control_decimation
        self.control_timestep = self.model.opt.timestep * control_decimation
        self.max_episode_steps = round(episode_seconds / self.control_timestep)
        self.command_range = command_range
        self.reward_config = reward_config
        if reward_config.reward_profile not in {
            FULL_REWARD_PROFILE,
            SIMPLE_REWARD_PROFILE,
            CHALLENGE_REWARD_PROFILE,
        }:
            raise ValueError(f"unsupported reward profile {reward_config.reward_profile!r}")
        self.push_force = push_force
        self.randomize_initial_state = randomize_initial_state
        self.rng = np.random.default_rng(seed)

        if added_payload_kg < 0.0:
            raise ValueError("added_payload_kg must be non-negative")
        self.payload_placement = payload_placement
        self.payload_offset_xyz = np.asarray(payload_offset_xyz(payload_placement))
        if abs(slope_degrees) > 30.0:
            raise ValueError("slope_degrees must be within [-30, 30]")

        self.disabled_joint_index = disabled_joint_index
        if self.disabled_joint_index is not None and not (
            0 <= self.disabled_joint_index < len(JOINT_NAMES)
        ):
            raise ValueError(
                f"disabled_joint_index must lie in [0, {len(JOINT_NAMES) - 1}]"
            )
        self.action_latency_steps = int(action_latency_steps)
        self.observation_noise_std = float(observation_noise_std)
        self._action_buffer: list[np.ndarray] = []
        self.use_gait_prior = use_gait_prior
        self.gait_prior_thigh_amplitude = gait_prior_thigh_amplitude
        self.gait_prior_calf_amplitude = gait_prior_calf_amplitude
        self.terminate_on_fall = terminate_on_fall

        # Model-level generalization perturbations must change the actual
        # dynamics. Payload is attached at the trunk COM and the plane itself
        # is rotated for slope tests. Changing gravity magnitude is retained as
        # a separate robustness hook and is never labelled as terrain slope.
        self.trunk_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk"
        )
        self.floor_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        if friction_scale != 1.0:
            self.model.geom_friction[:, 0] *= friction_scale
        if added_payload_kg and payload_placement == "symmetric":
            original_mass = float(self.model.body_mass[self.trunk_id])
            mass_ratio = (original_mass + added_payload_kg) / original_mass
            self.model.body_mass[self.trunk_id] += added_payload_kg
            # Model a lumped payload with the trunk's existing radius of
            # gyration, so translational and rotational inertia change together.
            self.model.body_inertia[self.trunk_id] *= mass_ratio
        elif added_payload_kg:
            mass, inertia, center = apply_lumped_payload(
                self.model.body_mass[self.trunk_id],
                self.model.body_inertia[self.trunk_id],
                self.model.body_ipos[self.trunk_id],
                added_payload_kg,
                self.payload_offset_xyz,
            )
            self.model.body_mass[self.trunk_id] = mass
            self.model.body_inertia[self.trunk_id] = inertia
            self.model.body_ipos[self.trunk_id] = center
        self.slope_degrees = float(slope_degrees)
        self.terrain_normal = slope_normal(self.slope_degrees)
        self.terrain_height_contract = TERRAIN_HEIGHT_CONTRACT
        if slope_degrees:
            self.model.geom_quat[self.floor_geom_id] = slope_quaternion(slope_degrees)
        if gravity_scale != 1.0:
            self.model.opt.gravity[:] = self.model.opt.gravity * gravity_scale
        if motor_strength_scale != 1.0:
            self.model.actuator_forcerange[:] *= motor_strength_scale
            self.model.actuator_gainprm[:, 0] *= motor_strength_scale
            self.model.actuator_biasprm[:, 1] *= motor_strength_scale

        self.joint_ids = np.asarray(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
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
        if self.disabled_joint_index is not None:
            # Match the MJX disabled-leg mechanism: keep the commanded target
            # observable, but clamp this actuator's available force to zero.
            # This is a limp joint, not a home-position lock.
            disabled_actuator_id = self.actuator_ids[self.disabled_joint_index]
            self.model.actuator_forcerange[disabled_actuator_id] = 0.0
        self.qpos_indices = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_indices = self.model.jnt_dofadr[self.joint_ids]
        self.home_controls = self.model.key_ctrl[0].copy()
        flat_home_qpos = self.model.key_qpos[0].copy()
        self.home_qpos = terrain_aligned_root_qpos(flat_home_qpos, self.slope_degrees)
        self.home_joint_positions = self.home_controls[self.actuator_ids]
        self.home_trunk_height = float(flat_home_qpos[2])
        self.hardware_torque_limits = np.asarray(
            get_simulation_robot("go1").torque_limit_nm,
            dtype=np.float64,
        )
        self.fall_clearance = 0.18
        self.action_half_ranges = np.asarray(
            [ACTION_HALF_RANGE_BY_TYPE[joint_type] for joint_type in JOINT_TYPES],
            dtype=np.float64,
        )
        for policy_index, actuator_id in enumerate(self.actuator_ids):
            lower, upper = self.model.actuator_ctrlrange[actuator_id]
            home = self.home_joint_positions[policy_index]
            half_range = self.action_half_ranges[policy_index]
            if home - half_range < lower or home + half_range > upper:
                # clamp the half range so the command envelope stays feasible.
                self.action_half_ranges[policy_index] = min(
                    home - lower, upper - home, half_range
                )

        # Recompute derived model constants after mass or geometry changes.
        mujoco.mj_setConst(self.model, self.data)
        self.foot_geom_ids = np.asarray(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in FOOT_GEOM_NAMES
            ],
            dtype=int,
        )
        self.foot_geom_to_leg = {
            int(geom_id): leg_index
            for leg_index, geom_id in enumerate(self.foot_geom_ids)
        }

        self.observation_dimension = len(OBSERVATION_NAMES)
        self.observation_shape = (len(JOINT_NAMES), self.observation_dimension)
        self.action_dimension = len(JOINT_NAMES)

        self.episode_step = 0
        self.previous_actions = np.zeros(12, dtype=np.float32)
        self.command = np.zeros(3, dtype=np.float64)  # vx, vy, yaw_rate
        self.air_time = np.zeros(4, dtype=np.float64)
        self.previous_contacts = np.ones(4, dtype=bool)
        self.gait_phase = 0.0

    # -- command sampling -------------------------------------------------

    def sample_command(self) -> np.ndarray:
        if self.rng.random() < self.command_range.zero_command_probability:
            return np.zeros(3, dtype=np.float64)
        forward = self.rng.uniform(
            self.command_range.forward_min, self.command_range.forward_max
        )
        lateral = (
            self.rng.uniform(
                -self.command_range.lateral_max, self.command_range.lateral_max
            )
            if self.command_range.lateral_max > 0.0
            else 0.0
        )
        yaw_rate = self.rng.uniform(
            -self.command_range.yaw_rate_max, self.command_range.yaw_rate_max
        )
        return np.asarray([forward, lateral, yaw_rate], dtype=np.float64)

    # -- reset / step -----------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        command: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.qpos[:] = self.home_qpos
        self.data.xfrc_applied.fill(0.0)
        self.episode_step = 0
        self.previous_actions.fill(0.0)
        self.air_time.fill(0.0)
        self.previous_contacts = np.ones(4, dtype=bool)
        self.gait_phase = float(self.rng.uniform(0.0, 2.0 * np.pi))
        self._action_buffer = []

        if self.randomize_initial_state:
            joint_noise = self.rng.uniform(-0.04, 0.04, size=12)
            self.data.qpos[self.qpos_indices] += joint_noise
            self.data.qvel[0] += self.rng.uniform(-0.05, 0.05)

        self.command = (
            self.sample_command() if command is None else np.asarray(command, float)
        )
        self.data.ctrl[:] = self.home_controls
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), self._diagnostics(np.zeros(12))

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, float]]:
        actions = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
        if actions.shape != (12,):
            raise ValueError(f"expected action shape (12,), received {actions.shape}")

        # action latency: apply the action from `action_latency_steps` ago.
        if self.action_latency_steps > 0:
            self._action_buffer.append(actions.copy())
            if len(self._action_buffer) > self.action_latency_steps:
                actions = self._action_buffer.pop(0)
            else:
                actions = np.zeros(12)

        # rhythmic gait prior: the policy outputs a residual on top of a stable
        # in-place stepping pattern, so the default behaviour already cycles the
        # feet in a trot rhythm and the policy only has to learn propulsion and
        # balance. This makes from-scratch walking tractable without massively
        # parallel simulation.
        if self.use_gait_prior:
            actions = np.clip(actions + self.gait_prior_offsets(), -1.0, 1.0)

        controls = self.home_controls.copy()
        for policy_index, actuator_id in enumerate(self.actuator_ids):
            lower, upper = self.model.actuator_ctrlrange[actuator_id]
            controls[actuator_id] = np.clip(
                self.home_joint_positions[policy_index]
                + self.action_half_ranges[policy_index] * actions[policy_index],
                lower,
                upper,
            )
        self.data.ctrl[:] = controls

        if self.push_force > 0.0:
            angle = self.rng.uniform(0.0, 2.0 * np.pi)
            self.data.xfrc_applied.fill(0.0)
            if self.rng.random() < 0.02:
                self.data.xfrc_applied[self.trunk_id, :2] = self.push_force * np.array(
                    [np.cos(angle), np.sin(angle)]
                )

        # foot positions before the physics advance, so stance slip can be
        # measured over exactly one control step (mirrors the MJX env).
        foot_xy_before = self.data.geom_xpos[self.foot_geom_ids, :2].copy()
        for _ in range(self.control_decimation):
            mujoco.mj_step(self.model, self.data)
        self.episode_step += 1
        self.gait_phase = (
            self.gait_phase + 2.0 * np.pi * GAIT_FREQUENCY_HZ * self.control_timestep
        ) % (2.0 * np.pi)

        contacts = self.foot_contacts()
        # air-time bookkeeping: reward a foot that just touched down after swing.
        newly_landed = contacts & (~self.previous_contacts)
        landed_air_time = np.where(newly_landed, self.air_time, 0.0)
        self.air_time = np.where(contacts, 0.0, self.air_time + self.control_timestep)
        # keep the pre-update contact set: the challenge profile scores contact
        # *transitions*, which need both edges of the step.
        contacts_before = self.previous_contacts
        self.previous_contacts = contacts

        diagnostics = self._diagnostics(
            actions,
            landed_air_time=landed_air_time,
            contacts=contacts,
            previous_contacts=contacts_before,
            foot_xy_before=foot_xy_before,
        )
        reward = self.reward_from_components(diagnostics, self.reward_config)

        gravity = self.gravity_in_trunk_frame()
        finite = np.all(np.isfinite(self.data.qpos)) and np.all(
            np.isfinite(self.data.qvel)
        )
        trunk_clearance = self.trunk_clearance()
        fallen = trunk_clearance < self.fall_clearance or gravity[2] > -0.4
        # when terminate_on_fall is false the episode keeps running after a
        # stumble, so the policy can learn to recover and keep moving forward
        # rather than retreating to a safe stationary posture.
        terminated = (not finite) or (fallen and self.terminate_on_fall)
        truncated = self.episode_step >= self.max_episode_steps
        # apply the one-time fall penalty only when the fall ends the episode;
        # otherwise a fallen robot would be penalised every step and the policy
        # would over-avoid moving. when continuing, low posture reward suffices.
        if (
            fallen
            and self.terminate_on_fall
            and self.reward_config.reward_profile
            in {FULL_REWARD_PROFILE, CHALLENGE_REWARD_PROFILE}
        ):
            reward -= self.reward_config.fall_penalty

        self.previous_actions = actions.astype(np.float32)
        diagnostics["reward"] = float(reward)
        diagnostics["terminated_by_fall"] = float(fallen)
        return self._observation(), float(reward), terminated, truncated, diagnostics

    # -- sensing ----------------------------------------------------------

    def gait_prior_offsets(self) -> np.ndarray:
        """Trot-rhythm normalized action offsets at the current gait phase."""
        # diagonal pairs share phase; the other diagonal is a half cycle out.
        leg_phase = {"FL": 0.0, "RR": 0.0, "FR": np.pi, "RL": np.pi}
        offsets = np.zeros(12)
        for joint_index, name in enumerate(JOINT_NAMES):
            leg, part = name.split("_")[0], name.split("_")[1]
            phase = self.gait_phase + leg_phase[leg]
            if part == "thigh":
                offsets[joint_index] = self.gait_prior_thigh_amplitude * np.sin(phase)
            elif part == "calf":
                # flex the knee (negative offset lifts the foot) during the
                # forward swing half of the cycle.
                offsets[joint_index] = -self.gait_prior_calf_amplitude * max(
                    np.cos(phase), 0.0
                )
        return offsets

    def foot_contacts(self) -> np.ndarray:
        contacts = np.zeros(4, dtype=bool)
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if geom1 == self.floor_geom_id and geom2 in self.foot_geom_to_leg:
                contacts[self.foot_geom_to_leg[geom2]] = True
            elif geom2 == self.floor_geom_id and geom1 in self.foot_geom_to_leg:
                contacts[self.foot_geom_to_leg[geom1]] = True
        return contacts

    def body_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.trunk_id, velocity, 1
        )
        return velocity[3:6], velocity[0:3]  # linear, angular (body frame)

    def gravity_in_trunk_frame(self) -> np.ndarray:
        rotation = self.data.xmat[self.trunk_id].reshape(3, 3)
        return rotation.T @ np.array([0.0, 0.0, -1.0])

    def terrain_clearance(self, position: np.ndarray) -> float:
        return float(np.dot(self.terrain_normal, np.asarray(position, dtype=np.float64)))

    def trunk_clearance(self) -> float:
        return self.terrain_clearance(self.data.xpos[self.trunk_id])

    def joint_torques(self) -> np.ndarray:
        return self.data.actuator_force[self.actuator_ids]

    # -- reward -----------------------------------------------------------

    @staticmethod
    def reward_from_components(
        components: dict[str, float], config: VelocityRewardConfig
    ) -> float:
        if config.reward_profile == SIMPLE_REWARD_PROFILE:
            return float(simple_reward_from_components(components))
        if config.reward_profile == CHALLENGE_REWARD_PROFILE:
            return float(challenge_reward_from_components(components, config))
        if config.reward_profile != FULL_REWARD_PROFILE:
            raise ValueError(f"unsupported reward profile {config.reward_profile!r}")
        return float(
            config.linear_tracking_weight * components["linear_tracking_reward"]
            + config.forward_progress_weight * components["forward_progress_reward"]
            + config.yaw_tracking_weight * components["yaw_tracking_reward"]
            + config.yaw_progress_weight * components.get("yaw_progress_reward", 0.0)
            + config.upright_weight * components["upright_reward"]
            + config.height_weight * components["height_reward"]
            + config.air_time_weight * components["air_time_reward"]
            # alive bonus gated by uprightness: a fallen robot earns ~0, not a
            # free bonus, so recovering and moving beats lying still.
            + config.alive_weight * components["upright_reward"]
            - config.torque_penalty_weight * components["torque_cost"]
            - config.action_rate_penalty_weight * components["action_rate_cost"]
            - config.joint_velocity_penalty_weight * components["joint_velocity_cost"]
            - config.vertical_velocity_penalty_weight
            * components["vertical_velocity_cost"]
            - config.yaw_rate_penalty_weight
            * components.get("yaw_rate_cost", 0.0)
            - config.foot_slip_penalty_weight
            * components.get("foot_slip_speed", 0.0)
            - config.actuator_saturation_penalty_weight
            * components.get("actuator_saturation_fraction", 0.0)
        )

    def _diagnostics(
        self,
        actions: np.ndarray,
        landed_air_time: np.ndarray | None = None,
        contacts: np.ndarray | None = None,
        previous_contacts: np.ndarray | None = None,
        foot_xy_before: np.ndarray | None = None,
    ) -> dict[str, float]:
        if landed_air_time is None:
            landed_air_time = np.zeros(4)
        if contacts is None:
            contacts = self.previous_contacts
        if previous_contacts is None:
            previous_contacts = contacts
        config = self.reward_config
        linear_velocity, angular_velocity = self.body_velocity()
        gravity = self.gravity_in_trunk_frame()
        torques = self.joint_torques()
        normalized_joint_velocities = self.data.qvel[self.qvel_indices] / 12.0

        linear_error = np.array(
            [self.command[0] - linear_velocity[0], self.command[1] - linear_velocity[1]]
        )
        yaw_error = self.command[2] - angular_velocity[2]
        twist_error = np.asarray(
            [linear_error[0], linear_error[1], yaw_error], dtype=np.float64
        )
        normalized_twist_error = twist_error / np.asarray(
            SIMPLE_TWIST_ERROR_SCALES, dtype=np.float64
        )
        height = float(self.data.xpos[self.trunk_id, 2])
        clearance = self.trunk_clearance()

        # Air-time reward encourages stepping for any commanded planar motion,
        # including strafing.  A turn in place is shaped by yaw progress instead.
        planar_command = self.command[:2]
        planar_speed = float(np.linalg.norm(planar_command))
        air_time_reward = float(
            np.sum(
                np.clip(landed_air_time, 0.0, config.target_air_time)
                * (planar_speed > 0.05)
            )
        )

        # Directional planar progress gives a local gradient out of standing
        # still for forward, lateral, and compound commands alike.  Near a true
        # planar stand command, reward absence of drift in both horizontal axes.
        upright_factor = float(
            np.exp(-config.upright_scale * float(gravity[:2] @ gravity[:2]))
        )
        command_yaw = float(self.command[2])
        # Mirrors the MJX branch exactly. The standing branches belong
        # to a hold command only, and planar progress is signed rather than
        # rectified so oscillating in place cannot farm the forward half-cycle.
        moving_command = (planar_speed > 0.05) or (abs(command_yaw) > 0.05)
        if planar_speed > 0.05:
            progress = float(linear_velocity[:2] @ planar_command / planar_speed)
            signed_progress = float(
                np.clip(progress, -planar_speed, planar_speed) / planar_speed
            )
            forward_progress_reward = (
                signed_progress * upright_factor
                if signed_progress > 0.0
                else signed_progress
            )
        elif moving_command:
            forward_progress_reward = 0.0
        else:
            forward_progress_reward = float(
                np.exp(-4.0 * float(linear_velocity[:2] @ linear_velocity[:2]))
            )

        if abs(command_yaw) > 0.05:
            yaw_progress = float(angular_velocity[2]) * np.sign(command_yaw)
            signed_yaw_progress = float(
                np.clip(yaw_progress, -abs(command_yaw), abs(command_yaw))
                / abs(command_yaw)
            )
            yaw_progress_reward = (
                signed_yaw_progress * upright_factor
                if signed_yaw_progress > 0.0
                else signed_yaw_progress
            )
        elif moving_command:
            yaw_progress_reward = 0.0
        else:
            yaw_progress_reward = float(np.exp(-4.0 * angular_velocity[2] ** 2))

        # Motion-quality terms of ``challenge_locomotion_v2``. These mirror the
        # MJX formulas exactly so the CPU task stays a usable parity reference
        # for the profile; ``tests/test_reward_profiles.py`` checks the parity.
        contacts_now = np.asarray(contacts, dtype=np.float64)
        contacts_before = np.asarray(previous_contacts, dtype=np.float64)
        number_of_contacts = float(np.sum(contacts_now))
        target_contacts = 2.0  # two feet under any moving command, as in mjx_velocity_env
        support_quality_reward = float(
            np.exp(
                -1.5
                * (
                    number_of_contacts
                    - (target_contacts if moving_command else 4.0)
                )
                ** 2
            )
        )
        contact_transitions = float(np.sum(np.abs(contacts_now - contacts_before)))
        synchronized_contact_transition_cost = float(
            (contact_transitions >= 3.0) and moving_command
        )
        flight_indicator = float((number_of_contacts < 0.5) and moving_command)
        body_angular_velocity_cost = float(
            np.clip(np.mean(angular_velocity[:2] ** 2), 0.0, COST_CLIP)
        )
        normalized_posture = (
            self.data.qpos[self.qpos_indices] - self.home_joint_positions
        ) / np.maximum(self.action_half_ranges, 1e-6)
        posture_cost = float(
            np.clip(np.mean(normalized_posture**2), 0.0, COST_CLIP)
        )

        # Stance slip, excluding the touchdown sample: impact velocity is not
        # slip, so a foot counts only when in contact on consecutive steps.
        if foot_xy_before is None:
            foot_slip_speed = 0.0
        else:
            foot_speed = (
                np.linalg.norm(
                    self.data.geom_xpos[self.foot_geom_ids, :2] - foot_xy_before,
                    axis=-1,
                )
                / self.control_timestep
            )
            persistent_contacts = contacts_now * contacts_before
            persistent_count = float(np.sum(persistent_contacts))
            foot_slip_speed = float(
                np.sum(foot_speed * persistent_contacts)
                / max(persistent_count, 1.0)
                * (persistent_count > 0.0)
            )

        # Same helper the MJX env uses: the limit is max(|low|, |high|), not the
        # upper bound, so an asymmetric force range cannot be misread.
        actual_torque_limits = actuator_force_limits_from_range(
            self.model.actuator_forcerange[self.actuator_ids]
        )
        # A limp actuator is excluded from healthy-actuator denominators, exactly
        # as in the MJX diagnostic mask; counting it would dilute the fraction.
        healthy = np.ones(len(self.actuator_ids), dtype=bool)
        if self.disabled_joint_index is not None:
            healthy[self.disabled_joint_index] = False
        actuator_saturation_fraction = float(
            np.sum(healthy & (np.abs(torques) >= 0.98 * actual_torque_limits))
        ) / max(float(np.sum(healthy)), 1.0)

        components = {
            "linear_tracking_reward": float(
                np.exp(-config.linear_tracking_scale * float(linear_error @ linear_error))
            ),
            "support_quality_reward": support_quality_reward,
            "foot_slip_speed": foot_slip_speed,
            "actuator_saturation_fraction": actuator_saturation_fraction,
            "synchronized_contact_transition_cost": (
                synchronized_contact_transition_cost
            ),
            "flight_indicator": flight_indicator,
            "body_angular_velocity_cost": body_angular_velocity_cost,
            "posture_cost": posture_cost,
            # The CPU task has no challenge course geometry, so there is nothing
            # for the robot to collide with.  Reported as an explicit zero rather
            # than omitted, so a missing key can never be mistaken for no contact.
            "obstacle_contact_cost": 0.0,
            "forward_progress_reward": forward_progress_reward,
            "yaw_tracking_reward": float(
                np.exp(-config.yaw_tracking_scale * yaw_error**2)
            ),
            "yaw_progress_reward": yaw_progress_reward,
            "upright_reward": float(
                np.exp(-config.upright_scale * float(gravity[:2] @ gravity[:2]))
            ),
            "height_reward": float(
                np.exp(
                    -config.height_scale * (clearance - self.home_trunk_height) ** 2
                )
            ),
            "air_time_reward": air_time_reward,
            "torque_cost": float(np.mean(torques**2)),
            "action_rate_cost": float(
                np.mean((actions - self.previous_actions) ** 2)
            ),
            "joint_velocity_cost": float(np.mean(normalized_joint_velocities**2)),
            "vertical_velocity_cost": float(linear_velocity[2] ** 2),
            "yaw_rate_cost": float(angular_velocity[2] ** 2),
            "simple_twist_tracking_reward": float(
                np.exp(-float(np.mean(normalized_twist_error**2)))
            ),
            "simple_upright_reward": float(np.clip(-gravity[2], 0.0, 1.0)),
            "normalized_torque_cost": float(
                np.mean((torques / self.hardware_torque_limits) ** 2)
            ),
            "normalized_action_rate_cost": float(
                np.mean(((actions - self.previous_actions) / 2.0) ** 2)
            ),
        }
        components.update(
            {
                "time": float(self.episode_step * self.control_timestep),
                "trunk_height": height,
                "trunk_clearance": clearance,
                "forward_velocity": float(linear_velocity[0]),
                "lateral_velocity": float(linear_velocity[1]),
                "yaw_rate": float(angular_velocity[2]),
                "command_vx": float(self.command[0]),
                "command_vy": float(self.command[1]),
                "command_yaw_rate": float(self.command[2]),
                "linear_tracking_error": float(np.linalg.norm(linear_error)),
                "yaw_tracking_error": float(abs(yaw_error)),
                "tilt_norm": float(np.linalg.norm(gravity[:2])),
                "number_of_contacts": float(np.sum(self.previous_contacts)),
            }
        )
        return components

    # -- observation ------------------------------------------------------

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
        observations[:, 3] = self.command[0]
        observations[:, 4] = self.command[1]
        observations[:, 5] = self.command[2]
        observations[:, 6] = linear_velocity[0]
        observations[:, 7] = linear_velocity[1]
        observations[:, 8] = linear_velocity[2]
        observations[:, 9:12] = gravity
        observations[:, 12] = np.sin(self.gait_phase)
        observations[:, 13] = np.cos(self.gait_phase)
        if self.observation_noise_std > 0.0:
            observations = observations + self.rng.normal(
                0.0, self.observation_noise_std, size=observations.shape
            ).astype(np.float32)
        return observations
