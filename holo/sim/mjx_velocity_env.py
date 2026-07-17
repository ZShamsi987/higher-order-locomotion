"""Brax/MJX velocity-tracking environment for GPU-parallel training.

This is the accelerator counterpart to :mod:`holo.tasks.velocity`. It uses the
same normalized residual action convention across Go1, Go2, and ANYmal-C,
canonicalizing robot-specific joint names and axis signs so one policy can be
evaluated zero-shot on another morphology, and it exposes per-step rollout
diagnostics (tracking, contacts, torque headroom, gait coordinates). The
action-rate reward is computed on the applied motor action, after any gait prior
or deployment controller, so residual policies pay for command rate rather than
the oscillator's amplitude. JAX, Brax, and MuJoCo are optional: importing
``holo`` or running the CPU tests does not require them.
"""

# Config defaults keep older checkpoints loadable; ``use_gait_prior`` and
# ``use_phase_clock`` can turn off the gait prior and clock. Observation order,
# canonical joint order, and contact metrics are shared with training, export,
# the Isaac backend, and deployment checks, so they must not change silently.

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from holo.deployment.controller import DeploymentControllerSpec, apply_action_filter_jax
from holo.deployment.contact_estimator import (
    ContactEstimatorSpec,
    update_contact_estimate_jax,
)
from holo.morphology.cell_complex import FOOT_NAMES, FULL_FOOT_EDGES
from holo.policies.gait_command import (
    COMMANDABLE_GAITS,
    GAIT_MATCH_SCALE,
    command_from_gait,
    gait_coordinate_solver,
    interpolate_command,
)
from holo.policies.cpg_spec import (
    PART_AMPLITUDES,
    PART_PHASE_OFFSETS,
    SIDE_SIGNS,
)
from holo.policies.joint_type_policy import JOINT_NAMES, JOINT_TYPES, LEGS
from holo.sim.obs_masks import GAIT_COMMAND_COLUMNS, observation_mask, sensor_noise_mask
from holo.sim.domain_randomization import actuator_force_limits_from_range
from holo.sim.robot_model import get_simulation_robot
from holo.sim.obstacle_course import HeadingLockedCorridorSpec
from holo.course.contract import ExteroceptionSpec, challenge_contract
from holo.course.layouts import ChallengeLayout
from holo.course.sensing import (
    HEIGHT_GRID_FAR_M,
    HEIGHT_GRID_HALF_WIDTH_M,
    HEIGHT_GRID_NEAR_M,
    ray_plane_height_m,
)
from holo.sim.terrain import (
    MIXED_TERRAIN_PROFILE,
    PROCEDURAL_TERRAIN_CONTRACT,
    TERRAIN_HEIGHT_CONTRACT,
    compile_terrain_bank,
    compile_terrain_model,
    slope_normal,
    slope_quaternion,
    terrain_aligned_root_qpos,
)
from holo.sim.payload import payload_offset_xyz
from holo.tasks.velocity import (
    ACTION_HALF_RANGE_BY_TYPE,
    COST_CLIP,
    DEFAULT_COMMAND_RANGE,
    DEFAULT_REWARD_CONFIG,
    GAIT_FREQUENCY_HZ,
    OBSERVATION_NAMES,
    VelocityCommandRange,
    VelocityRewardConfig,
)
from holo.tasks.reward_profiles import (
    CHALLENGE_REWARD_PROFILE,
    FULL_REWARD_PROFILE,
    SIMPLE_REWARD_PROFILE,
    SIMPLE_TWIST_ERROR_SCALES,
    READABLE_REWARD_PROFILES,
    SUPPORTED_REWARD_PROFILES,
    challenge_reward_from_components,
    simple_reward_from_components,
)
from holo.tasks.primitive_velocity import PRIMITIVE_NAMES


try:  # JAX alone is enough to test the temporal gait objective.
    import jax
    import jax.numpy as jnp
except ModuleNotFoundError:  # pragma: no cover
    jax = None
    jnp = None

try:  # pragma: no cover - needs the GPU simulation stack.
    import mujoco
    from brax import math
    from brax.envs.base import PipelineEnv, State
    from brax.io import mjcf
except ModuleNotFoundError:  # pragma: no cover - keeps CPU-only imports light.
    mujoco = None
    math = None
    PipelineEnv = object
    State = object
    mjcf = None


def course_collision_contact_mask(
    geom1,
    geom2,
    distance,
    *,
    robot_geom_ids,
    foot_geom_ids,
    obstacle_geom_ids,
    boundary_geom_ids,
    low_bar_geom_ids,
    array_module=None,
):
    """Classify penetrating course contacts as collisions, with low bars as foot support.

    Ordinary obstacles and course boundaries collide with every robot geom.
    Low bars are support surfaces for the designated feet only, so contact by a
    leg, trunk, or other robot geom remains a collision.  ``array_module`` lets
    the identical predicate serve traced JAX reward code and NumPy reporting.
    """
    xp = jnp if array_module is None else array_module
    geom1_is_robot = xp.isin(geom1, xp.asarray(robot_geom_ids))
    geom2_is_robot = xp.isin(geom2, xp.asarray(robot_geom_ids))
    geom1_is_foot = xp.isin(geom1, xp.asarray(foot_geom_ids))
    geom2_is_foot = xp.isin(geom2, xp.asarray(foot_geom_ids))
    hard_course_ids = xp.concatenate(
        (xp.asarray(obstacle_geom_ids), xp.asarray(boundary_geom_ids))
    )
    geom1_is_hard_course = xp.isin(geom1, hard_course_ids)
    geom2_is_hard_course = xp.isin(geom2, hard_course_ids)
    geom1_is_low_bar = xp.isin(geom1, xp.asarray(low_bar_geom_ids))
    geom2_is_low_bar = xp.isin(geom2, xp.asarray(low_bar_geom_ids))
    hard_course_contact = (
        (geom1_is_robot & geom2_is_hard_course)
        | (geom2_is_robot & geom1_is_hard_course)
    )
    nonfoot_low_bar_contact = (
        (geom1_is_robot & ~geom1_is_foot & geom2_is_low_bar)
        | (geom2_is_robot & ~geom2_is_foot & geom1_is_low_bar)
    )
    return (hard_course_contact | nonfoot_low_bar_contact) & (distance < 0.0)


def foot_support_force_from_contacts(
    geom1,
    geom2,
    distance,
    *,
    foot_geom_ids,
    support_geom_ids,
):
    """Return per-foot penetration-derived load on floor or steppable curbs."""
    penetration_force = jnp.maximum(-distance, 0.0) * 10_000.0
    geom1_is_support = jnp.isin(geom1, jnp.asarray(support_geom_ids))
    geom2_is_support = jnp.isin(geom2, jnp.asarray(support_geom_ids))
    foot_is_geom1 = jnp.asarray(foot_geom_ids)[:, None] == geom1[None, :]
    foot_is_geom2 = jnp.asarray(foot_geom_ids)[:, None] == geom2[None, :]
    foot_support = (
        (foot_is_geom1 & geom2_is_support[None, :])
        | (foot_is_geom2 & geom1_is_support[None, :])
    )
    return jnp.sum(
        jnp.where(foot_support, penetration_force[None, :], 0.0), axis=-1
    ).astype(jnp.float32)


# Exteroception geometry, read from the contract rather than re-typed. Every ray
# count, field of view, range, and cast height used by the fan comes from here, so
# the observation stays consistent with the contract's ``contract_sha256``.
EXTEROCEPTION_SPEC = ExteroceptionSpec()


ROLLOUT_METRIC_KEYS = (
    "linear_tracking_reward", "forward_progress_reward", "yaw_tracking_reward",
    "yaw_progress_reward", "upright_reward", "height_reward", "air_time_reward",
    "torque_cost", "action_rate_cost", "joint_velocity_cost", "vertical_velocity_cost",
    "yaw_rate_cost", "trunk_height", "trunk_clearance", "forward_velocity",
    "lateral_velocity", "yaw_rate", "command_vx", "command_vy", "command_yaw_rate",
    "linear_tracking_error", "yaw_tracking_error", "tilt_norm", "tilt_rad",
    "number_of_contacts", "foot_slip_speed", "joint_range_violation_fraction",
    "max_abs_torque", "max_abs_joint_velocity", "torque_headroom_fraction",
    "hardware_torque_headroom_fraction", "hardware_torque_feasible",
    "diagnostic_active_actuator_fraction", "disabled_actuators_quiet",
    "disabled_actuator_max_abs_force", "actual_actuator_force_limit_min",
    "hardware_torque_limit_min",
    "actuator_feasible", "actuator_saturation_fraction", "reward", "terminated_by_fall",
    "numerical_divergence",
    "support_quality_reward", "synchronized_contact_transition_cost",
    "body_angular_velocity_cost", "posture_cost", "flight_indicator",
    "geometric_flight_indicator", "geometric_contact_count",
    "foot_clearance_reward", "mean_swing_foot_height_m",
    "obstacle_contact_cost",
    "simple_twist_tracking_reward", "simple_upright_reward",
    "normalized_torque_cost", "normalized_action_rate_cost",
    "primitive_id", "primitive_intensity", "gait_match_reward", "gait_coordinate_error",
    "gait_cycling_score", "gait_executed_trot", "gait_executed_pace",
    "gait_executed_bound", "gait_command_trot", "gait_command_pace", "gait_command_bound",
)


@dataclass(frozen=True)
class MJXVelocityConfig:
    """Configuration for the MJX velocity task."""

    task: str = "velocity"
    robot: str = "go1"
    command_range: VelocityCommandRange = DEFAULT_COMMAND_RANGE
    reward_config: VelocityRewardConfig = DEFAULT_REWARD_CONFIG
    control_decimation: int = 10
    episode_seconds: float = 8.0
    randomize_initial_state: bool = True
    use_gait_prior: bool = True
    use_phase_clock: bool = True
    phase_clock_observed: bool = True
    include_angular_velocity: bool = False
    include_linear_acceleration: bool = False
    include_contacts: bool = False
    observation_history_steps: int = 1
    gait_prior_thigh_amplitude: float = 0.18
    gait_prior_calf_amplitude: float = 0.45
    gait_prior_frequency_hz: float = GAIT_FREQUENCY_HZ
    gait_prior_amplitude_scale: float = 1.0
    terminate_on_fall: bool = True
    observation_clip: float = 10.0
    # Shared with the NumPy task so both backends clip identically.
    cost_clip: float = COST_CLIP
    reward_clip_min: float = -20.0
    reward_clip_max: float = 10.0
    backend: str = "mjx"
    number_of_primitives: int = len(PRIMITIVE_NAMES)
    primitive_intensity_min: float = 0.4
    primitive_intensity_max: float = 1.0
    observation_mode: str = "full"
    observation_noise_std: float = 0.0
    action_latency_steps: int = 0
    action_latency_min_steps: int | None = None
    action_latency_max_steps: int | None = None
    motor_strength_scale: float = 1.0
    disabled_joint_index: int | None = None
    disabled_leg: str | None = None
    policy_action_scale: float = 1.0
    deployment_controller_enabled: bool = False
    deployment_action_magnitude_limit: float = 0.65
    deployment_action_slew_limit: float = 0.10
    observation_noise_std_min: float | None = None
    observation_noise_std_max: float | None = None
    contact_dropout_probability: float = 0.0
    contact_estimator: ContactEstimatorSpec = ContactEstimatorSpec()
    actuator_gain_scale: float = 1.0
    friction_scale: float = 1.0
    mass_scale: float = 1.0
    added_payload_kg: float = 0.0
    payload_placement: str = "symmetric"
    slope_degrees: float = 0.0
    # ``flat`` is the plain ground plane; other values select a procedural terrain.
    terrain_profile: str = "flat"
    terrain_seed: int = 0
    # C5 mixed terrain.  When ``terrain_profile`` is ``mixed`` the environment
    # holds a fixed bank of realizations and draws one at every episode reset, so
    # a policy cannot specialize to one heightfield.  ``uniform_heightfield``
    # re-expresses flat as a zero-relief heightfield and must be set for every C5
    # run, mixed or single-terrain, so all of them use the same floor model.
    terrain_bank_members: tuple[tuple[str, int], ...] | None = None
    uniform_heightfield: bool = False
    # Derive each bank member's obstacle course from the training-layout
    # generator, so the mixed run sees exactly the layouts its single-terrain
    # counterparts train on.
    terrain_bank_use_training_layouts: bool = False
    # Anti-bypass corridor, used only for evaluation. Training stays on the
    # plain flat task; the corridor changes neither observations nor rewards.
    heading_locked_corridor: bool = False
    obstacle_height_m: float = 0.0
    # Obstacle-course exteroception. ``blind`` keeps the proprioceptive
    # observation shape; sighted modes add sensor columns and need fresh training.
    exteroception_mode: str = "blind"
    exteroception_range_noise_std_m: float = 0.015
    exteroception_dropout_probability: float = 0.05
    challenge_layout: ChallengeLayout | None = None
    # Waypoint training.  Each episode draws one goal in a reproducible
    # body-relative sector and turns it into the policy's velocity command.
    # Off by default.
    randomized_waypoint_training: bool = False
    randomized_waypoint_min_range_m: float = 1.0
    randomized_waypoint_max_range_m: float = 6.0
    randomized_waypoint_bearing_limit_rad: float = float(np.pi / 2.0)
    fixed_waypoint_training: bool = False
    fixed_waypoint_range_m: float = 3.5
    contact_time_constant: float | None = None
    contact_damping_ratio: float | None = None
    # Gait-command interface. The reward is evaluated over this causal
    # contact window, not from a one-frame support partition. It adds no clock to
    # the observation or policy, but it requires every foot to cycle.
    gait_match_weight: float = 2.0
    gait_match_scale: float = GAIT_MATCH_SCALE
    gait_history_steps: int = 128
    gait_commands: tuple[str, ...] = COMMANDABLE_GAITS
    gait_transition_probability: float = 0.50
    gait_intermediate_probability: float = 0.25
    gait_transition_start_fraction: float = 0.25
    gait_transition_duration_fraction: float = 0.50
    gait_transition_bins: int = 65
    gait_max_transitions_per_window: int = 24


def _require_gpu_deps() -> None:
    if jax is None or jnp is None or mujoco is None or mjcf is None:
        raise ModuleNotFoundError(
            "MJXVelocityTrackingEnv requires jax, brax, mujoco, and mujoco-mjx. "
            "Install them with: pip install -e '.[sim]'."
        )


def split_reset_rng(rng):
    """One-use PRNG partition for reset sampling and future step noise."""
    if jax is None:
        raise ModuleNotFoundError("split_reset_rng requires JAX")
    return jax.random.split(rng, 7)


def temporal_gait_components_jax(
    contact_history,
    gait_command,
    gait_solver,
    *,
    scale: float = GAIT_MATCH_SCALE,
    minimum_transitions_per_foot: int = 2,
    maximum_transitions_per_foot: int = 24,
):
    """JAX twin of ``policies.gait_command.temporal_gait_components``.

    Kept as a standalone function so parity tests exercise the exact function
    used by MJX rather than a hand-written approximation of it.
    """
    if jnp is None:
        raise ModuleNotFoundError("temporal_gait_components_jax requires JAX")
    if maximum_transitions_per_foot < minimum_transitions_per_foot:
        raise ValueError("maximum transitions must not be below the minimum")
    binary = (contact_history > 0.5).astype(jnp.float32)
    sources = jnp.asarray(
        [FOOT_NAMES.index(source) for source, _ in FULL_FOOT_EDGES], dtype=jnp.int32
    )
    targets = jnp.asarray(
        [FOOT_NAMES.index(target) for _, target in FULL_FOOT_EDGES], dtype=jnp.int32
    )
    differences = jnp.abs(binary[:, sources] - binary[:, targets])
    agreements = 1.0 - 2.0 * differences
    executed = jnp.mean(agreements @ gait_solver.T, axis=0)
    target = gait_command - jnp.mean(gait_command)
    actual = executed - jnp.mean(executed)
    target_norm = jnp.linalg.norm(target)
    actual_norm = jnp.linalg.norm(actual)
    cosine = jnp.clip(
        jnp.dot(actual, target) / jnp.maximum(actual_norm * target_norm, 1e-12),
        -1.0,
        1.0,
    )
    direction_defined = (target_norm > 1e-9) & (actual_norm > 1e-9)
    duty = jnp.mean(binary, axis=0)
    transitions = jnp.sum(jnp.abs(binary[1:] - binary[:-1]), axis=0)
    coverage = 2.0 * jnp.minimum(duty, 1.0 - duty)
    enough_transitions = jnp.minimum(
        transitions / float(minimum_transitions_per_foot), 1.0
    )
    scaled_maximum = jnp.ceil(
        maximum_transitions_per_foot * binary.shape[0] / 128.0
    )
    chatter_penalty = jnp.clip(scaled_maximum + 1.0 - transitions, 0.0, 1.0)
    cycling = jnp.all(
        (coverage > 0.0)
        & (enough_transitions >= 1.0)
        & (chatter_penalty >= 1.0)
    ).astype(jnp.float32)
    return {
        "reward": jnp.clip(cycling * direction_defined * (cosine > 0.0) * jnp.exp(-scale * (1.0 - cosine)), 0.0, 1.0),
        # 1-cos(theta) lies in [0, 2].  Report the finite worst case at the
        # gait-plane origin instead of NaN, so an undefined direction is not
        # mistaken for a numerical failure.
        "coordinate_error": jnp.where(direction_defined, 1.0 - cosine, 2.0),
        "cycling_score": cycling,
        "executed_coordinates": executed,
        "duty": duty,
        "transitions": transitions,
    }


class MJXVelocityTrackingEnv(PipelineEnv):
    """GPU-parallel quadruped velocity task with canonical robot I/O."""

    def __init__(self, config: MJXVelocityConfig | None = None) -> None:
        _require_gpu_deps()
        self.config = config or MJXVelocityConfig()
        # Accept READABLE rather than only SUPPORTED profiles, so configs saved
        # under the simple profile's former name still load.
        if self.config.reward_config.reward_profile not in READABLE_REWARD_PROFILES:
            raise ValueError(
                "unsupported reward profile "
                f"{self.config.reward_config.reward_profile!r}"
            )
        self._contact_estimator = self.config.contact_estimator
        self._runtime_contact_estimator = replace(
            self.config.contact_estimator,
            dropout_probability=self.config.contact_dropout_probability,
        )
        if self.config.task not in {"velocity", "primitive", "gait"}:
            raise ValueError(
                f"unsupported MJX task {self.config.task!r}; "
                "expected 'velocity', 'primitive', or 'gait'"
            )
        if self.config.task == "gait":
            if not self.config.gait_commands:
                raise ValueError("the gait task needs at least one commandable gait")
            unknown = set(self.config.gait_commands) - set(COMMANDABLE_GAITS)
            if unknown:
                raise ValueError(
                    f"unknown gait commands {sorted(unknown)!r}; "
                    f"commandable: {COMMANDABLE_GAITS}"
                )
            if self.config.use_gait_prior and not self.config.use_phase_clock:
                raise ValueError("a gait-task CPG prior requires an internal oscillator")
            if self.config.gait_prior_frequency_hz <= 0.0:
                raise ValueError("gait prior frequency must be positive")
            if self.config.gait_prior_amplitude_scale <= 0.0:
                raise ValueError("gait prior amplitude scale must be positive")
            if self.config.gait_match_weight <= 0.0:
                raise ValueError("gait_match_weight must be positive for the gait task")
            if self.config.gait_history_steps < 128:
                raise ValueError("the gait activity contract needs at least 128 contact-history steps")
            if not 0.0 <= self.config.gait_transition_probability <= 1.0:
                raise ValueError("gait_transition_probability must lie in [0, 1]")
            if not 0.0 <= self.config.gait_intermediate_probability <= 1.0:
                raise ValueError("gait_intermediate_probability must lie in [0, 1]")
            if self.config.gait_transition_probability + self.config.gait_intermediate_probability > 1.0:
                raise ValueError("gait schedule probabilities must sum to at most one")
            if not 0.0 <= self.config.gait_transition_start_fraction < 1.0:
                raise ValueError("gait transition start fraction must lie in [0, 1)")
            if not 0.0 < self.config.gait_transition_duration_fraction <= 1.0:
                raise ValueError("gait transition duration fraction must lie in (0, 1]")
            if self.config.gait_transition_bins < 3:
                raise ValueError("gait transitions need at least three command bins")
        if self.config.task == "primitive" and self.config.number_of_primitives != len(PRIMITIVE_NAMES):
            raise ValueError(
                "primitive MJX task currently expects the four old-plan "
                f"primitives: {PRIMITIVE_NAMES}"
            )
        if self.config.observation_mode not in {"full", "real"}:
            raise ValueError("observation_mode must be 'full' or 'real'")
        if self.config.exteroception_mode not in {"blind", "planar", "planar_height"}:
            raise ValueError("exteroception_mode must be blind, planar, or planar_height")
        if self.config.exteroception_range_noise_std_m < 0.0:
            raise ValueError("exteroception range noise must be non-negative")
        if not 0.0 <= self.config.exteroception_dropout_probability < 1.0:
            raise ValueError("exteroception dropout must lie in [0, 1)")
        if self.config.randomized_waypoint_training:
            if not (
                0.0 < self.config.randomized_waypoint_min_range_m
                <= self.config.randomized_waypoint_max_range_m
            ):
                raise ValueError("randomized waypoint range must be positive and ordered")
            if not 0.0 < self.config.randomized_waypoint_bearing_limit_rad <= np.pi:
                raise ValueError("randomized waypoint bearing limit must lie in (0, pi]")
            if self.config.command_range.yaw_rate_max <= 0.0:
                raise ValueError("randomized waypoints require a nonzero yaw-rate range")
        if self.config.fixed_waypoint_training:
            if self.config.randomized_waypoint_training:
                raise ValueError("choose either randomized or fixed waypoint training")
            if self.config.fixed_waypoint_range_m <= 0.0:
                raise ValueError("fixed waypoint range must be positive")
            if self.config.command_range.yaw_rate_max <= 0.0:
                raise ValueError("fixed waypoints require a nonzero yaw-rate range")
        mode_weights = self.config.command_range.command_mode_weights
        if len(mode_weights) != 4 or any(weight < 0.0 for weight in mode_weights) or not np.isclose(sum(mode_weights), 1.0):
            raise ValueError("command-mode weights must be non-negative and sum to one")
        if self.config.action_latency_steps < 0:
            raise ValueError("action_latency_steps must be non-negative")
        if self.config.observation_history_steps < 1:
            raise ValueError("observation_history_steps must be positive")
        if self.config.include_linear_acceleration and not (
            self.config.include_angular_velocity and self.config.include_contacts
        ):
            raise ValueError(
                "linear acceleration is supported by the complete hardware IMU/contact layout"
            )
        if not 0.0 <= self.config.contact_dropout_probability <= 1.0:
            raise ValueError("contact_dropout_probability must lie in [0, 1]")
        if not 0.0 < self.config.motor_strength_scale <= 1.5:
            raise ValueError("motor_strength_scale must lie in (0, 1.5]")
        if self.config.disabled_joint_index is not None and not (
            0 <= self.config.disabled_joint_index < len(JOINT_NAMES)
        ):
            raise ValueError(
                f"disabled_joint_index must lie in [0, {len(JOINT_NAMES) - 1}]"
            )
        if self.config.disabled_leg is not None and self.config.disabled_leg not in LEGS:
            raise ValueError(f"disabled_leg must be one of {LEGS}")
        # A disabled-leg run may also disable a single joint. Both interventions
        # stay explicit in the config; their force ranges are zeroed
        # independently below.
        if not 0.1 <= self.config.policy_action_scale <= 1.0:
            raise ValueError("policy_action_scale must lie in [0.1, 1.0]")
        if self.config.deployment_controller_enabled and self.config.use_gait_prior:
            raise ValueError("deployment-controller evaluations cannot add a gait prior")
        if not 0.1 <= self.config.actuator_gain_scale <= 2.0:
            raise ValueError("actuator_gain_scale must lie in [0.1, 2.0]")
        if self.config.friction_scale <= 0.0 or self.config.mass_scale <= 0.0:
            raise ValueError("friction_scale and mass_scale must be positive")
        if self.config.added_payload_kg < 0.0:
            raise ValueError("added_payload_kg must be non-negative")
        payload_offset_xyz(self.config.payload_placement)
        if abs(self.config.slope_degrees) > 30.0:
            raise ValueError("slope_degrees must be within [-30, 30]")
        if self.config.terrain_profile != "flat" and self.config.slope_degrees:
            raise ValueError(
                "procedural terrain profiles and the legacy rotated slope are "
                "separate treatments and cannot be combined"
            )
        if self.config.terrain_seed < 0:
            raise ValueError("terrain_seed must be non-negative")
        if self.config.terrain_profile == MIXED_TERRAIN_PROFILE:
            if not self.config.terrain_bank_members:
                raise ValueError(
                    "the mixed terrain arm requires explicit terrain_bank_members"
                )
            if self.config.challenge_layout is not None:
                raise ValueError(
                    "a mixed-terrain run carries one layout per bank member; set "
                    "terrain_bank_use_training_layouts instead of challenge_layout"
                )
            if self.config.slope_degrees or self.config.heading_locked_corridor:
                raise ValueError(
                    "the mixed terrain arm is incompatible with the legacy slope "
                    "and the anti-bypass corridor"
                )
        elif self.config.terrain_bank_members is not None:
            raise ValueError(
                "terrain_bank_members is only meaningful for the mixed terrain arm"
            )
        if (
            self.config.terrain_bank_use_training_layouts
            and self.config.terrain_profile != MIXED_TERRAIN_PROFILE
        ):
            raise ValueError(
                "terrain_bank_use_training_layouts requires the mixed terrain arm"
            )
        if self.config.heading_locked_corridor and (
            self.config.terrain_profile != "flat" or self.config.slope_degrees
        ):
            raise ValueError("anti-bypass heading-locked corridor requires flat, unsloped terrain")
        if self.config.heading_locked_corridor and self.config.challenge_layout is not None:
            raise ValueError("legacy anti-bypass corridor and course layout are mutually exclusive")
        if self.config.challenge_layout is not None and (
            self.config.challenge_layout.terrain_profile != self.config.terrain_profile
        ):
            raise ValueError("challenge layout and environment terrain must match")
        if not self.config.heading_locked_corridor and self.config.obstacle_height_m != 0.0:
            raise ValueError("obstacle height requires heading_locked_corridor=True")
        if self.config.contact_time_constant is not None and self.config.contact_time_constant <= 0.0:
            raise ValueError("contact_time_constant must be positive")
        if self.config.contact_damping_ratio is not None and self.config.contact_damping_ratio <= 0.0:
            raise ValueError("contact_damping_ratio must be positive")
        self._validate_optional_range(
            "action latency",
            self.config.action_latency_min_steps,
            self.config.action_latency_max_steps,
            minimum=0.0,
        )
        self._validate_optional_range(
            "observation noise",
            self.config.observation_noise_std_min,
            self.config.observation_noise_std_max,
            minimum=0.0,
        )
        self._max_action_latency_steps = max(
            self.config.action_latency_steps,
            self.config.action_latency_max_steps or 0,
        )

        self.robot_spec = get_simulation_robot(self.config.robot)
        model_path = self.robot_spec.model_path
        self.obstacle_course = (
            HeadingLockedCorridorSpec(self.config.obstacle_height_m)
            if self.config.heading_locked_corridor else None
        )
        self._terrain_bank = None
        self._terrain_bank_arrays: dict[str, jax.Array] | None = None
        if self.config.terrain_profile == MIXED_TERRAIN_PROFILE:
            self._terrain_bank = compile_terrain_bank(
                model_path,
                members=self.config.terrain_bank_members,
                challenge_layouts=self._terrain_bank_challenge_layouts(),
            )
            mj_model = self._terrain_bank.donor_model
            # The donor's own terrain is never used unswapped: every reset
            # installs an explicit bank member, including index 0.
            applied_terrain = self._terrain_bank.entries[0].terrain
        else:
            mj_model, applied_terrain = compile_terrain_model(
                model_path,
                profile_name=self.config.terrain_profile,
                seed=self.config.terrain_seed,
                obstacle_course=self.obstacle_course,
                challenge_layout=self.config.challenge_layout,
                uniform_heightfield=self.config.uniform_heightfield,
            )
        # ``load_model`` is required for procedural height data because loading
        # the original path would silently discard the compiled terrain.  The
        # same path is used for flat runs so model construction stays uniform.
        sys = mjcf.load_model(mj_model)
        trunk_id = mujoco.mj_name2id(
            mj_model,
            mujoco.mjtObj.mjOBJ_BODY,
            self.robot_spec.trunk_body_name,
        )
        floor_geom_ids = np.asarray(
            [
                geom_id
                for geom_id in range(mj_model.ngeom)
                if int(mj_model.geom_bodyid[geom_id]) == 0
                and int(mj_model.geom_type[geom_id])
                in {
                    int(mujoco.mjtGeom.mjGEOM_PLANE),
                    int(mujoco.mjtGeom.mjGEOM_HFIELD),
                }
            ],
            dtype=np.int32,
        )
        if trunk_id < 0 or len(floor_geom_ids) == 0:
            raise ValueError(f"failed to resolve trunk or ground for {self.config.robot}")
        self._corridor_wall_geom_ids = np.asarray(
            [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f"holo_corridor_wall_{side}") for side in ("left", "right")]
            if self.obstacle_course is not None else [], dtype=np.int32
        )
        obstacle_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "holo_obstacle_bar")
        self._obstacle_geom_ids = np.asarray([obstacle_id] if obstacle_id >= 0 else [], dtype=np.int32)
        sight_geom_ids = np.asarray(
            [
                geom_id
                for geom_id in range(mj_model.ngeom)
                if int(mj_model.geom_bodyid[geom_id]) == 0
                and int(mj_model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_BOX)
                and (
                    (mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "")
                    .startswith(("holo_", "challenge_"))
                )
            ],
            dtype=np.int32,
        )
        self._challenge_obstacle_geom_ids = np.asarray(
            [
                geom_id
                for geom_id in range(mj_model.ngeom)
                if (
                    mujoco.mj_id2name(
                        mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
                    )
                    or ""
                ).startswith("challenge_")
                and "_boundary_" not in (
                    mujoco.mj_id2name(
                        mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
                    )
                    or ""
                )
                and "_low_bar_" not in (
                    mujoco.mj_id2name(
                        mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
                    )
                    or ""
                )
            ],
            dtype=np.int32,
        )
        self._challenge_boundary_geom_ids = np.asarray(
            [
                geom_id
                for geom_id in range(mj_model.ngeom)
                if "_boundary_" in (
                    mujoco.mj_id2name(
                        mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
                    )
                    or ""
                )
            ],
            dtype=np.int32,
        )
        self._challenge_low_bar_geom_ids = np.asarray(
            [
                geom_id
                for geom_id in range(mj_model.ngeom)
                if "_low_bar_" in (
                    mujoco.mj_id2name(
                        mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
                    )
                    or ""
                )
            ],
            dtype=np.int32,
        )
        self._robot_geom_ids = np.asarray(
            [
                geom_id
                for geom_id in range(mj_model.ngeom)
                if int(mj_model.geom_bodyid[geom_id]) != 0
            ],
            dtype=np.int32,
        )
        self._exteroception_box_centers = jnp.asarray(
            mj_model.geom_pos[sight_geom_ids, :2] if sight_geom_ids.size else np.empty((0, 2)),
            dtype=jnp.float32,
        )
        self._exteroception_box_half_sizes = jnp.asarray(
            mj_model.geom_size[sight_geom_ids, :2] if sight_geom_ids.size else np.empty((0, 2)),
            dtype=jnp.float32,
        )
        self._exteroception_box_tops = jnp.asarray(
            (mj_model.geom_pos[sight_geom_ids, 2] + mj_model.geom_size[sight_geom_ids, 2])
            if sight_geom_ids.size else np.empty((0,)),
            dtype=jnp.float32,
        )
        self._exteroception_box_bottoms = jnp.asarray(
            (mj_model.geom_pos[sight_geom_ids, 2] - mj_model.geom_size[sight_geom_ids, 2])
            if sight_geom_ids.size else np.empty((0,)),
            dtype=jnp.float32,
        )
        fixed_replacements = {}
        if self.config.friction_scale != 1.0:
            fixed_replacements["geom_friction"] = sys.geom_friction.at[:, 0].multiply(
                self.config.friction_scale
            )
        if self.config.mass_scale != 1.0:
            fixed_replacements["body_mass"] = sys.body_mass * self.config.mass_scale
            fixed_replacements["body_inertia"] = sys.body_inertia * self.config.mass_scale
        if self.config.added_payload_kg:
            body_mass = fixed_replacements.get("body_mass", sys.body_mass)
            body_inertia = fixed_replacements.get("body_inertia", sys.body_inertia)
            original_trunk_mass = body_mass[trunk_id]
            if self.config.payload_placement == "symmetric":
                payload_ratio = (
                    original_trunk_mass + self.config.added_payload_kg
                ) / original_trunk_mass
                fixed_replacements["body_mass"] = body_mass.at[trunk_id].add(
                    self.config.added_payload_kg
                )
                fixed_replacements["body_inertia"] = body_inertia.at[trunk_id].multiply(
                    payload_ratio
                )
            else:
                # A laterally offset point mass changes both COM and principal
                # moments.  Keep the update in JAX so it remains part of the
                # compiled environment rather than a host-only annotation.
                if not hasattr(sys, "body_ipos"):
                    raise RuntimeError(
                        "MJX system lacks body_ipos; asymmetric payload cannot run"
                    )
                old_com = sys.body_ipos[trunk_id]
                offset = jnp.asarray(
                    payload_offset_xyz(self.config.payload_placement),
                    dtype=old_com.dtype,
                )
                payload_mass = jnp.asarray(
                    self.config.added_payload_kg, dtype=old_com.dtype
                )
                combined_mass = original_trunk_mass + payload_mass
                new_com = (
                    original_trunk_mass * old_com + payload_mass * offset
                ) / combined_mass
                body_shift = old_com - new_com
                payload_shift = offset - new_com
                body_parallel_axis = original_trunk_mass * (
                    jnp.dot(body_shift, body_shift) - body_shift * body_shift
                )
                payload_parallel_axis = payload_mass * (
                    jnp.dot(payload_shift, payload_shift) - payload_shift * payload_shift
                )
                fixed_replacements["body_mass"] = body_mass.at[trunk_id].set(
                    combined_mass
                )
                fixed_replacements["body_inertia"] = body_inertia.at[trunk_id].set(
                    body_inertia[trunk_id]
                    + body_parallel_axis
                    + payload_parallel_axis
                )
                fixed_replacements["body_ipos"] = sys.body_ipos.at[trunk_id].set(
                    new_com
                )
        terrain_normal = jnp.asarray(
            slope_normal(self.config.slope_degrees), dtype=jnp.float32
        )
        if self.config.slope_degrees:
            slope_quat = jnp.asarray(
                slope_quaternion(self.config.slope_degrees),
                dtype=sys.geom_quat.dtype,
            )
            fixed_replacements["geom_quat"] = sys.geom_quat.at[
                jnp.asarray(floor_geom_ids)
            ].set(slope_quat)
        if self.config.contact_time_constant is not None:
            fixed_replacements["geom_solref"] = sys.geom_solref.at[:, 0].set(
                self.config.contact_time_constant
            )
        if self.config.contact_damping_ratio is not None:
            contact_solref = fixed_replacements.get("geom_solref", sys.geom_solref)
            fixed_replacements["geom_solref"] = contact_solref.at[:, 1].set(
                self.config.contact_damping_ratio
            )
        if fixed_replacements:
            sys = sys.tree_replace(fixed_replacements)
        actuator_ids_for_scale = np.asarray(
            [
                mujoco.mj_name2id(
                    mj_model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    name,
                )
                for name in self.robot_spec.actuator_names
            ],
            dtype=np.int32,
        )
        if np.any(actuator_ids_for_scale < 0):
            raise ValueError(f"failed to resolve {self.config.robot} actuators")
        # Keep the vendor XML pristine, but make the loaded MJX system obey the
        # declared physical robot envelope.  In particular, Go2 HFE/KFE are
        # ±45.43 N m rather than the menagerie MJX asset's stale ±24 N m.
        hardware_torque_limits = np.asarray(
            self.robot_spec.torque_limit_nm, dtype=np.float32
        )
        hardware_force_ranges = np.column_stack(
            (-hardware_torque_limits, hardware_torque_limits)
        )
        mj_model.actuator_forcerange[actuator_ids_for_scale] = hardware_force_ranges
        sys = sys.tree_replace(
            {
                "actuator_forcerange": sys.actuator_forcerange.at[
                    jnp.asarray(actuator_ids_for_scale)
                ].set(jnp.asarray(hardware_force_ranges, dtype=sys.actuator_forcerange.dtype))
            }
        )
        if self.config.actuator_gain_scale != 1.0:
            scale_ids = jnp.asarray(actuator_ids_for_scale)
            sys = sys.tree_replace(
                {
                    "actuator_gainprm": sys.actuator_gainprm.at[scale_ids].multiply(
                        self.config.actuator_gain_scale
                    ),
                    "actuator_biasprm": sys.actuator_biasprm.at[scale_ids].multiply(
                        self.config.actuator_gain_scale
                    ),
                }
            )
        if self.config.motor_strength_scale != 1.0:
            scale_ids = jnp.asarray(actuator_ids_for_scale)
            sys = sys.tree_replace(
                {
                    "actuator_forcerange": sys.actuator_forcerange.at[scale_ids].multiply(
                        self.config.motor_strength_scale
                    )
                }
            )
        if self.config.disabled_leg is not None:
            leg_position = LEGS.index(self.config.disabled_leg)
            disabled_ids = jnp.asarray(
                actuator_ids_for_scale[3 * leg_position : 3 * leg_position + 3]
            )
            sys = sys.tree_replace(
                {
                    "actuator_forcerange": sys.actuator_forcerange.at[disabled_ids].set(
                        0.0
                    )
                }
            )
        if self.config.disabled_joint_index is not None:
            # A disabled joint is limp, like each actuator of a disabled leg.
            # Holding its target at home would instead model a locked,
            # fully-actuated joint and overstate robustness.
            disabled_id = int(
                actuator_ids_for_scale[self.config.disabled_joint_index]
            )
            sys = sys.tree_replace(
                {
                    "actuator_forcerange": sys.actuator_forcerange.at[disabled_id].set(
                        0.0
                    )
                }
            )

        # mjx-jax does not implement the go1 xml's default elliptical condim=1
        # contact combination. pyramidal cones are the standard mjx-compatible
        # setting and are parity-checked before training.
        if self.config.backend == "mjx":
            sys = sys.tree_replace(
                {
                    "opt.solver": mujoco.mjtSolver.mjSOL_NEWTON,
                    "opt.cone": mujoco.mjtCone.mjCONE_PYRAMIDAL,
                    "opt.disableflags": mujoco.mjtDisableBit.mjDSBL_EULERDAMP,
                    "opt.iterations": 1,
                    "opt.ls_iterations": 4,
                }
            )

        super().__init__(
            sys=sys,
            backend=self.config.backend,
            n_frames=self.config.control_decimation,
        )

        if self._terrain_bank is not None:
            # Stack once at construction; every reset only gathers a row.
            self._terrain_bank_arrays = {
                field: jnp.asarray(values)
                for field, values in self._terrain_bank.swapped.items()
            }

        self._mj_model = mj_model
        keyframe_id = mujoco.mj_name2id(
            mj_model,
            mujoco.mjtObj.mjOBJ_KEY,
            self.robot_spec.keyframe_name,
        )
        if keyframe_id < 0:
            raise ValueError(
                f"{self.config.robot} model has no {self.robot_spec.keyframe_name!r} keyframe"
            )
        home_qpos = np.asarray(mj_model.key_qpos[keyframe_id], dtype=np.float32).copy()
        flat_home_trunk_height = float(home_qpos[2])
        home_qpos = terrain_aligned_root_qpos(
            home_qpos, self.config.slope_degrees
        ).astype(np.float32)
        home_qvel = np.asarray(mj_model.key_qvel[keyframe_id], dtype=np.float32).copy()
        home_ctrl = np.asarray(mj_model.key_ctrl[keyframe_id], dtype=np.float32).copy()

        joint_ids = np.asarray(
            [
                mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in self.robot_spec.model_joint_names
            ],
            dtype=np.int32,
        )
        actuator_ids = np.asarray(
            [
                mujoco.mj_name2id(
                    mj_model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    name,
                )
                for name in self.robot_spec.actuator_names
            ],
            dtype=np.int32,
        )
        if self.robot_spec.foot_geom_names is not None:
            foot_geom_ids = np.asarray(
                [
                    mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)
                    for name in self.robot_spec.foot_geom_names
                ],
                dtype=np.int32,
            )
        else:
            foot_geom_ids_list: list[int] = []
            for body_name in self.robot_spec.foot_body_names or ():
                body_id = mujoco.mj_name2id(
                    mj_model, mujoco.mjtObj.mjOBJ_BODY, body_name
                )
                candidates = [
                    geom_id
                    for geom_id in range(mj_model.ngeom)
                    if int(mj_model.geom_bodyid[geom_id]) == body_id
                    and int(mj_model.geom_type[geom_id])
                    == int(mujoco.mjtGeom.mjGEOM_SPHERE)
                ]
                if len(candidates) != 1:
                    raise ValueError(
                        f"expected one spherical foot geom in {body_name}, got {candidates}"
                    )
                foot_geom_ids_list.append(candidates[0])
            foot_geom_ids = np.asarray(foot_geom_ids_list, dtype=np.int32)
        if np.any(joint_ids < 0) or np.any(actuator_ids < 0) or np.any(foot_geom_ids < 0):
            raise ValueError(f"failed to resolve all {self.config.robot} model names")
        self._qpos_indices = jnp.asarray(mj_model.jnt_qposadr[joint_ids])
        self._qvel_indices = jnp.asarray(mj_model.jnt_dofadr[joint_ids])
        self._actuator_ids = jnp.asarray(actuator_ids)
        self._hardware_torque_limits = jnp.asarray(
            self.robot_spec.torque_limit_nm, dtype=jnp.float32
        )
        self._foot_geom_ids = jnp.asarray(foot_geom_ids)
        self._floor_geom_ids = jnp.asarray(floor_geom_ids)
        self._canonical_signs = jnp.asarray(
            self.robot_spec.canonical_signs, dtype=jnp.float32
        )
        home_joint_positions = home_qpos[mj_model.jnt_qposadr[joint_ids]]
        # position actuators must target the keyframe joint angles. anymal's
        # keyframe omits ctrl values, so blindly using key_ctrl would command a
        # crouched zero pose on reset.
        home_ctrl[actuator_ids] = home_joint_positions
        self._home_qpos = jnp.asarray(home_qpos, dtype=jnp.float32)
        self._home_qvel = jnp.asarray(home_qvel, dtype=jnp.float32)
        self._home_ctrl = jnp.asarray(home_ctrl, dtype=jnp.float32)
        self._home_joint_positions = jnp.asarray(
            home_joint_positions, dtype=jnp.float32
        )
        self._home_trunk_height = flat_home_trunk_height
        self._home_trunk_clearance = flat_home_trunk_height
        self._fall_clearance = (
            self.robot_spec.fall_height_fraction * self._home_trunk_clearance
        )
        self._terrain_normal = terrain_normal
        self._applied_terrain = applied_terrain
        self._terrain_height_contract = (
            PROCEDURAL_TERRAIN_CONTRACT
            if applied_terrain.profile.uses_heightfield
            else TERRAIN_HEIGHT_CONTRACT
        )
        self._terrain_height_data = jnp.asarray(
            applied_terrain.normalized_heights, dtype=jnp.float32
        )
        self._terrain_center_height = jnp.asarray(
            applied_terrain.center_height_m, dtype=jnp.float32
        )
        # Metres represented by a normalized height of 1.0. Equals the profile's
        # own relief for a standalone terrain and the shared power-of-two scale
        # under the uniform/bank representation.
        self._terrain_elevation_scale = jnp.asarray(
            applied_terrain.effective_elevation_scale_m, dtype=jnp.float32
        )
        if self._terrain_bank is not None:
            # Analytic height queries must follow the swapped collision terrain,
            # so keep the same per-member grids the physics bank installs.
            self._terrain_bank_height_data = jnp.stack(
                [
                    jnp.asarray(entry.terrain.normalized_heights, dtype=jnp.float32)
                    for entry in self._terrain_bank.entries
                ]
            )
            self._terrain_bank_center_height = jnp.asarray(
                [entry.terrain.center_height_m for entry in self._terrain_bank.entries],
                dtype=jnp.float32,
            )
        self._joint_lower = jnp.asarray(mj_model.jnt_range[joint_ids, 0])
        self._joint_upper = jnp.asarray(mj_model.jnt_range[joint_ids, 1])
        diagnostic_actuator_mask = np.ones(len(actuator_ids), dtype=bool)
        if self.config.disabled_leg is not None:
            disabled_start = 3 * LEGS.index(self.config.disabled_leg)
            diagnostic_actuator_mask[disabled_start : disabled_start + 3] = False
        if self.config.disabled_joint_index is not None:
            # A limp actuator is excluded from healthy-actuator denominators,
            # but remains separately asserted quiet below.
            diagnostic_actuator_mask[self.config.disabled_joint_index] = False
        self._diagnostic_actuator_mask = jnp.asarray(diagnostic_actuator_mask)
        # brax/mjx link arrays omit the world body, so mujoco body id 1 maps to
        # link index 0.
        self._trunk_link_index = int(trunk_id - 1)

        half_ranges = np.asarray(
            [ACTION_HALF_RANGE_BY_TYPE[joint_type] for joint_type in JOINT_TYPES],
            dtype=np.float32,
        )
        for policy_index, actuator_id in enumerate(actuator_ids):
            lower, upper = mj_model.actuator_ctrlrange[actuator_id]
            home = home_joint_positions[policy_index]
            half_ranges[policy_index] = min(
                home - lower,
                upper - home,
                half_ranges[policy_index],
            )
        self._action_half_ranges = jnp.asarray(half_ranges)
        self._deployment_controller = DeploymentControllerSpec(
            policy_action_scale=self.config.policy_action_scale,
            action_magnitude_limit=self.config.deployment_action_magnitude_limit,
            action_slew_limit=self.config.deployment_action_slew_limit,
            home_pose=tuple(float(value) for value in home_joint_positions),
            joint_half_ranges=tuple(float(value) for value in half_ranges),
            joint_signs=tuple(float(value) for value in self.robot_spec.canonical_signs),
            position_lower=tuple(float(value) for value in mj_model.jnt_range[joint_ids, 0]),
            position_upper=tuple(float(value) for value in mj_model.jnt_range[joint_ids, 1]),
            control_hz=1.0 / self.dt,
        )
        self._gravity_world = jnp.asarray([0.0, 0.0, -1.0], dtype=jnp.float32)
        self._leg_phase = jnp.asarray(
            [0.0, 0.0, 0.0, jnp.pi, jnp.pi, jnp.pi, jnp.pi, jnp.pi, jnp.pi, 0.0, 0.0, 0.0],
            dtype=jnp.float32,
        )
        self._thigh_mask = jnp.asarray(
            [1.0 if name.split("_")[1] == "thigh" else 0.0 for name in JOINT_NAMES],
            dtype=jnp.float32,
        )
        self._calf_mask = jnp.asarray(
            [1.0 if name.split("_")[1] == "calf" else 0.0 for name in JOINT_NAMES],
            dtype=jnp.float32,
        )
        self._cpg_part_phase = jnp.asarray(
            [PART_PHASE_OFFSETS[name.split("_")[1]] for name in JOINT_NAMES],
            dtype=jnp.float32,
        )
        self._cpg_part_amplitude = jnp.asarray(
            [PART_AMPLITUDES[name.split("_")[1]] for name in JOINT_NAMES],
            dtype=jnp.float32,
        )
        self._cpg_joint_sign = jnp.asarray(
            [
                SIDE_SIGNS[name.split("_")[0]]
                if name.split("_")[1] == "hip"
                else 1.0
                for name in JOINT_NAMES
            ],
            dtype=jnp.float32,
        )
        self._disabled_leg_joint_indices = jnp.asarray(
            [
                index
                for index, joint_name in enumerate(JOINT_NAMES)
                if self.config.disabled_leg is not None
                and joint_name.startswith(f"{self.config.disabled_leg}_")
            ],
            dtype=jnp.int32,
        )

        # Gait-command operators. `_gait_solver` is the same fixed 3x6 matrix the
        # offline reader uses (`policies.gait_command.gait_coordinate_solver`), so
        # the coordinate the environment rewards and the coordinate the report
        # measures are the same number. The edge index pairs turn a four-foot
        # contact vector into the six-edge agreement signal without any phase
        # estimate, history, or clock.
        foot_index = {foot: index for index, foot in enumerate(FOOT_NAMES)}
        self._gait_edge_sources = jnp.asarray(
            [foot_index[source] for source, _ in FULL_FOOT_EDGES], dtype=jnp.int32
        )
        self._gait_edge_targets = jnp.asarray(
            [foot_index[target] for _, target in FULL_FOOT_EDGES], dtype=jnp.int32
        )
        self._gait_solver = jnp.asarray(gait_coordinate_solver(), dtype=jnp.float32)
        pure_commands = [
            command_from_gait(gait)
            for gait in (self.config.gait_commands or COMMANDABLE_GAITS)
        ]
        self._gait_command_table = jnp.asarray(
            np.stack([command.coordinates for command in pure_commands]), dtype=jnp.float32
        )
        self._gait_leg_phase_table = jnp.asarray(
            np.stack([command.leg_phases for command in pure_commands]), dtype=jnp.float32
        )
        gait_names = self.config.gait_commands or COMMANDABLE_GAITS
        schedule_pairs = [
            (source, target)
            for source in gait_names
            for target in gait_names
            if source != target
        ]
        self._gait_schedule_pairs = tuple(schedule_pairs)
        self._gait_schedule_table = jnp.asarray(
            np.stack(
                [
                    np.stack(
                        [
                            interpolate_command(source, target, float(blend)).coordinates
                            for blend in np.linspace(0.0, 1.0, self.config.gait_transition_bins)
                        ]
                    )
                    for source, target in schedule_pairs
                ]
            ),
            dtype=jnp.float32,
        )
        self._gait_schedule_leg_phase_table = jnp.asarray(
            np.stack(
                [
                    np.stack(
                        [
                            interpolate_command(source, target, float(blend)).leg_phases
                            for blend in np.linspace(0.0, 1.0, self.config.gait_transition_bins)
                        ]
                    )
                    for source, target in schedule_pairs
                ]
            ),
            dtype=jnp.float32,
        )
        self._episode_control_steps = max(1, int(round(self.config.episode_seconds / self.dt)))
        self.render_camera = self.robot_spec.camera_name

    def render(
        self,
        trajectory: list,
        height: int = 240,
        width: int = 320,
        camera: str | None = None,
    ) -> list:
        """Render from the compiled MuJoCo model rather than the brax System.

        The brax System has no heightfield, so the inherited renderer draws the
        floor as a plane on every terrain. ``_mj_model`` is the model the terrain
        was compiled into, so rendering from it shows the ground the robot is
        actually walking on.
        """
        model = self._mj_model
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=height, width=width)
        frames = []
        try:
            for state in trajectory:
                qpos = np.asarray(
                    getattr(state, "qpos", None)
                    if getattr(state, "qpos", None) is not None
                    else state.q
                )
                qvel = np.asarray(
                    getattr(state, "qvel", None)
                    if getattr(state, "qvel", None) is not None
                    else state.qd
                )
                if qpos.shape[-1] != model.nq or qvel.shape[-1] != model.nv:
                    raise ValueError(
                        f"trajectory state does not match the model: got qpos "
                        f"{qpos.shape[-1]}/qvel {qvel.shape[-1]}, expected "
                        f"{model.nq}/{model.nv}"
                    )
                data.qpos[:] = qpos
                data.qvel[:] = qvel
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera if camera is not None else -1)
                frames.append(renderer.render())
        finally:
            renderer.close()
        return frames

    @staticmethod
    def _validate_optional_range(
        name: str,
        lower: float | int | None,
        upper: float | int | None,
        *,
        minimum: float,
    ) -> None:
        if (lower is None) != (upper is None):
            raise ValueError(f"{name} range requires both minimum and maximum")
        if lower is not None and (float(lower) < minimum or float(upper) < float(lower)):
            raise ValueError(f"invalid {name} range [{lower}, {upper}]")

    def _terrain_bank_challenge_layouts(self):
        """Per-member obstacle courses for a mixed-terrain run, or ``None``.

        Uses the single-terrain training-layout generator, so member ``p`` gets
        exactly the course of the single-terrain run on profile ``p``.
        """
        if not self.config.terrain_bank_use_training_layouts:
            return None
        from holo.course.layouts import challenge_training_layout

        return {
            (profile, int(seed)): challenge_training_layout(int(seed), profile)
            for profile, seed in self.config.terrain_bank_members
        }

    @property
    def terrain_bank(self):
        """The mixed-terrain bank, or ``None`` for a single-terrain run."""
        return self._terrain_bank

    def _sample_terrain_index(self, rng: jax.Array) -> jax.Array:
        """Draw one episode's terrain.

        Derived with ``fold_in`` rather than by consuming the reset key stream,
        so single-terrain runs draw the same reset randomness whether or not a
        bank exists.
        """
        if self._terrain_bank is None:
            return jnp.asarray(0, dtype=jnp.int32)
        return jax.random.randint(
            jax.random.fold_in(rng, 0x7E44A1),
            (),
            0,
            len(self._terrain_bank),
            dtype=jnp.int32,
        )

    def _terrain_sys(self, terrain_index: jax.Array):
        if self._terrain_bank_arrays is None:
            return self.sys
        return self.sys.tree_replace(
            {
                field: values[terrain_index]
                for field, values in self._terrain_bank_arrays.items()
            }
        )

    def _pipeline_init_on_terrain(self, terrain_index, q, qd, ctrl=None):
        return self._pipeline.init(
            self._terrain_sys(terrain_index), q, qd, None, ctrl, self._debug
        )

    def _pipeline_step_on_terrain(self, terrain_index, pipeline_state, action):
        sys = self._terrain_sys(terrain_index)

        def one_frame(state, _):
            return self._pipeline.step(sys, state, action, self._debug), None

        return jax.lax.scan(one_frame, pipeline_state, (), self._n_frames)[0]

    def reset(self, rng: jax.Array) -> State:
        rng, command_rng, gait_rng = jax.random.split(rng, 3)
        if self.config.task == "primitive":
            primitive_id, intensity, command = self._sample_primitive_command(command_rng)
        else:
            primitive_id = jnp.asarray(-1, dtype=jnp.int32)
            intensity = jnp.asarray(0.0, dtype=jnp.float32)
            command = self._sample_command(command_rng)
        if self.config.task == "gait":
            (
                gait_command,
                gait_leg_phases,
                gait_schedule_pair,
                gait_schedule_mode,
            ) = self._sample_gait_schedule(gait_rng)
        else:
            gait_command = self._sample_gait_command(gait_rng)
            gait_leg_phases = jnp.zeros((len(FOOT_NAMES),), dtype=jnp.float32)
            gait_schedule_pair = jnp.asarray(-1, dtype=jnp.int32)
            gait_schedule_mode = jnp.asarray(0, dtype=jnp.int32)
        return self._reset_from_command(
            rng, command, primitive_id, intensity, gait_command, gait_leg_phases,
            gait_schedule_pair=gait_schedule_pair,
            gait_schedule_mode=gait_schedule_mode,
        )

    def reset_with_primitive(
        self,
        rng: jax.Array,
        primitive_id: jax.Array,
        intensity: jax.Array,
    ) -> State:
        """Reset to a fixed motion primitive for deterministic primitive sweeps."""
        primitive_id = jnp.asarray(primitive_id, dtype=jnp.int32)
        intensity = jnp.asarray(intensity, dtype=jnp.float32)
        command = self._primitive_command(primitive_id, intensity)
        rng, gait_rng = jax.random.split(rng)
        return self._reset_from_command(
            rng, command, primitive_id, intensity, self._sample_gait_command(gait_rng),
            jnp.zeros((len(FOOT_NAMES),), dtype=jnp.float32),
        )

    def reset_with_command(self, rng: jax.Array, command: jax.Array) -> State:
        """Reset a velocity task to a fixed command for comparable evaluation."""
        if self.config.task != "velocity":
            raise ValueError("reset_with_command is only valid for the velocity task")
        rng, gait_rng = jax.random.split(rng)
        return self._reset_from_command(
            rng,
            jnp.asarray(command, dtype=jnp.float32),
            jnp.asarray(-1, dtype=jnp.int32),
            jnp.asarray(0.0, dtype=jnp.float32),
            self._sample_gait_command(gait_rng),
            jnp.zeros((len(FOOT_NAMES),), dtype=jnp.float32),
        )

    def set_velocity_command(self, state: State, command: jax.Array) -> State:
        """Update a waypoint controller's command without resetting physics.

        Gait policies share the velocity-command columns and keep their gait
        coordinates in separate observation columns.  Allowing both task
        families lets a trained gait checkpoint follow course waypoints without
        resetting or changing its commanded gait.
        """
        if self.config.task not in ("velocity", "gait"):
            raise ValueError(
                "set_velocity_command is only valid for velocity or gait tasks"
            )
        command = jnp.asarray(command, dtype=jnp.float32)
        if command.shape != (3,):
            raise ValueError("velocity command must contain vx, vy, and yaw rate")
        history = state.info["observation_history"].at[-1, :, 3:6].set(
            command[None, :]
        )
        info = {**state.info, "command": command, "observation_history": history}
        return state.replace(obs=self._flatten_observation_history(history), info=info)

    def reset_with_gait_command(
        self,
        rng: jax.Array,
        command: jax.Array,
        gait_command: jax.Array,
        gait_leg_phases: jax.Array,
    ) -> State:
        """Reset to a fixed velocity command and a fixed commanded gait.

        Used by the gait-command study: the same entry point drives the learned
        gait policy and the CPG baseline, so both are scored on identically
        initialized rollouts.
        """
        if self.config.task != "gait":
            raise ValueError("reset_with_gait_command is only valid for the gait task")
        return self._reset_from_command(
            rng,
            jnp.asarray(command, dtype=jnp.float32),
            jnp.asarray(-1, dtype=jnp.int32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(gait_command, dtype=jnp.float32),
            jnp.asarray(gait_leg_phases, dtype=jnp.float32),
        )

    def _sample_gait_command(self, rng: jax.Array) -> jax.Array:
        if self.config.task != "gait":
            return jnp.zeros((GAIT_COMMAND_COLUMNS,), dtype=jnp.float32)
        index = jax.random.randint(
            rng, (), minval=0, maxval=self._gait_command_table.shape[0], dtype=jnp.int32
        )
        return self._gait_command_table[index]

    def _sample_gait_schedule(self, rng: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Sample pure, intermediate, and within-episode transition commands."""
        mode_rng, pair_rng, blend_rng = jax.random.split(rng, 3)
        mode_draw = jax.random.uniform(mode_rng, ())
        transition = mode_draw < self.config.gait_transition_probability
        intermediate = (
            (mode_draw >= self.config.gait_transition_probability)
            & (
                mode_draw
                < self.config.gait_transition_probability
                + self.config.gait_intermediate_probability
            )
        )
        pair = jax.random.randint(
            pair_rng, (), 0, self._gait_schedule_table.shape[0], dtype=jnp.int32
        )
        blend_index = jax.random.randint(
            blend_rng,
            (),
            1,
            self.config.gait_transition_bins - 1,
            dtype=jnp.int32,
        )
        fixed_index = jnp.where(intermediate, blend_index, 0)
        command = self._gait_schedule_table[pair, fixed_index]
        leg_phases = self._gait_schedule_leg_phase_table[pair, fixed_index]
        mode = jnp.where(transition, 2, jnp.where(intermediate, 1, 0)).astype(jnp.int32)
        return command, leg_phases, pair, mode

    def _reset_from_command(
        self,
        rng: jax.Array,
        command: jax.Array,
        primitive_id: jax.Array,
        intensity: jax.Array,
        gait_command: jax.Array | None = None,
        gait_leg_phases: jax.Array | None = None,
        *,
        gait_schedule_pair: jax.Array | None = None,
        gait_schedule_mode: jax.Array | None = None,
    ) -> State:
        if gait_command is None:
            gait_command = jnp.zeros((GAIT_COMMAND_COLUMNS,), dtype=jnp.float32)
        if gait_leg_phases is None:
            if self.config.task == "gait" and self.config.use_gait_prior:
                raise ValueError("gait-task CPG requires an explicit private leg-phase command")
            gait_leg_phases = jnp.zeros((len(FOOT_NAMES),), dtype=jnp.float32)
        gait_leg_phases = jnp.asarray(gait_leg_phases, dtype=jnp.float32)
        if gait_leg_phases.shape != (len(FOOT_NAMES),):
            raise ValueError("private gait leg-phase command must have four entries")
        if gait_schedule_pair is None:
            gait_schedule_pair = jnp.asarray(-1, dtype=jnp.int32)
        if gait_schedule_mode is None:
            gait_schedule_mode = jnp.asarray(0, dtype=jnp.int32)
        (
            phase_rng,
            joint_rng,
            velocity_rng,
            reset_observation_rng,
            latency_rng,
            noise_scale_rng,
            step_rng,
        ) = split_reset_rng(rng)
        q = self._home_qpos
        qd = self._home_qvel
        if self.config.randomize_initial_state:
            joint_noise = jax.random.uniform(
                joint_rng,
                (len(JOINT_NAMES),),
                minval=-0.04,
                maxval=0.04,
            )
            q = q.at[self._qpos_indices].add(joint_noise)
            qd = qd.at[0].set(jax.random.uniform(velocity_rng, (), minval=-0.05, maxval=0.05))
        if self.obstacle_course is not None:
            lateral_rng, yaw_rng = jax.random.split(velocity_rng)
            lateral = jax.random.uniform(
                lateral_rng, (),
                minval=-self.obstacle_course.reset_lateral_jitter_m,
                maxval=self.obstacle_course.reset_lateral_jitter_m,
            )
            yaw = jax.random.uniform(
                yaw_rng, (),
                minval=-self.obstacle_course.reset_yaw_jitter_rad,
                maxval=self.obstacle_course.reset_yaw_jitter_rad,
            )
            q = q.at[1].add(lateral)
            q = q.at[3:7].set(
                jnp.asarray([jnp.cos(yaw / 2.0), 0.0, 0.0, jnp.sin(yaw / 2.0)])
            )
        if self.config.challenge_layout is not None:
            layout = self.config.challenge_layout
            pose = challenge_contract().initial_pose
            if self.config.randomize_initial_state:
                pose_rng = jax.random.fold_in(velocity_rng, 0xC06)
                longitudinal_rng, lateral_rng, yaw_rng = jax.random.split(pose_rng, 3)
                longitudinal = jax.random.uniform(
                    longitudinal_rng,
                    (),
                    minval=-pose.longitudinal_jitter_m,
                    maxval=pose.longitudinal_jitter_m,
                )
                lateral = jax.random.uniform(
                    lateral_rng,
                    (),
                    minval=-pose.lateral_jitter_m,
                    maxval=pose.lateral_jitter_m,
                )
                yaw_jitter = jax.random.uniform(
                    yaw_rng,
                    (),
                    minval=-pose.yaw_jitter_rad,
                    maxval=pose.yaw_jitter_rad,
                )
            else:
                longitudinal = lateral = yaw_jitter = 0.0
            q = q.at[0].set(layout.start_xy[0] + longitudinal)
            q = q.at[1].set(layout.start_xy[1] + lateral)
            yaw = layout.start_heading_rad + yaw_jitter
            q = q.at[3:7].set(
                jnp.asarray([jnp.cos(yaw / 2.0), 0.0, 0.0, jnp.sin(yaw / 2.0)])
            )

        gait_phase = jax.random.uniform(
            phase_rng, (), minval=0.0, maxval=2.0 * jnp.pi
        )
        terrain_index = self._sample_terrain_index(rng)
        pipeline_state = self._pipeline_init_on_terrain(
            terrain_index, q, qd, ctrl=self._home_ctrl
        )
        waypoint_target_xy = jnp.zeros((2,), dtype=jnp.float32)
        if self.config.randomized_waypoint_training or self.config.fixed_waypoint_training:
            if self.config.randomized_waypoint_training:
                target_rng = jax.random.fold_in(velocity_rng, 0xA11CE)
                range_rng, bearing_rng = jax.random.split(target_rng)
                distance = jax.random.uniform(
                    range_rng,
                    (),
                    minval=self.config.randomized_waypoint_min_range_m,
                    maxval=self.config.randomized_waypoint_max_range_m,
                )
                bearing = jax.random.uniform(
                    bearing_rng,
                    (),
                    minval=-self.config.randomized_waypoint_bearing_limit_rad,
                    maxval=self.config.randomized_waypoint_bearing_limit_rad,
                )
            else:
                distance = jnp.asarray(self.config.fixed_waypoint_range_m)
                bearing = jnp.asarray(0.0)
            yaw = 2.0 * jnp.arctan2(q[6], q[3])
            waypoint_target_xy = q[:2] + distance * jnp.asarray(
                [jnp.cos(yaw + bearing), jnp.sin(yaw + bearing)]
            )
            command = self._waypoint_velocity_command(q, waypoint_target_xy)
        previous_action = jnp.zeros((len(JOINT_NAMES),), dtype=jnp.float32)
        initial_contact_force = self._foot_normal_force_estimate(pipeline_state)
        initial_filtered_force = initial_contact_force
        previous_contacts = (
            initial_filtered_force >= self._contact_estimator.force_on_threshold_n
        ).astype(jnp.float32)
        contact_estimator_history = jnp.repeat(
            previous_contacts[None, :],
            self._contact_estimator.latency_steps + 1,
            axis=0,
        )
        air_time = jnp.zeros((len(LEGS),), dtype=jnp.float32)
        action_history = jnp.zeros(
            (self._max_action_latency_steps + 1, len(JOINT_NAMES)),
            dtype=jnp.float32,
        )
        latency_steps = self._sample_int_range(
            latency_rng,
            self.config.action_latency_min_steps,
            self.config.action_latency_max_steps,
            self.config.action_latency_steps,
        )
        # Motor weakness is represented by the simulator's actuator force range,
        # never by shrinking the policy action.  The scalar stays in ``info``
        # only so rollouts can report the effective envelope.
        motor_strength = jnp.asarray(
            self.config.motor_strength_scale, dtype=jnp.float32
        )
        observation_noise_std = self._sample_float_range(
            noise_scale_rng,
            self.config.observation_noise_std_min,
            self.config.observation_noise_std_max,
            self.config.observation_noise_std,
        )
        initial_acceleration = -self._gravity_in_trunk_frame(pipeline_state)
        observation_frame = self._get_obs(
            pipeline_state,
            previous_action,
            command,
            gait_phase,
            primitive_id,
            intensity,
            previous_contacts,
            initial_acceleration,
            observation_noise_std,
            reset_observation_rng,
            gait_command,
            terrain_index,
        )
        observation_history = jnp.repeat(
            observation_frame[None, :, :],
            self.config.observation_history_steps,
            axis=0,
        )
        obs = self._flatten_observation_history(observation_history)
        zero = jnp.array(0.0, dtype=jnp.float32)
        metrics = self._metrics_dict(zero)
        info = {
            "previous_action": previous_action,
            # Reward-only applied-action history. ``previous_action`` remains
            # the observation's policy-output history for non-deployment runs.
            "previous_applied_action": previous_action,
            "previous_contacts": previous_contacts,
            "contact_filtered_force": initial_filtered_force,
            "contact_estimator_current": previous_contacts,
            "contact_estimator_history": contact_estimator_history,
            "gait_contact_history": jnp.repeat(
                previous_contacts[None, :], self.config.gait_history_steps, axis=0
            ),
            "air_time": air_time,
            "command": command,
            "waypoint_target_xy": waypoint_target_xy,
            "gait_command": gait_command,
            # Private CPG-only command. It never enters _get_obs or policy state.
            "gait_private_leg_phases": gait_leg_phases,
            "gait_schedule_pair": gait_schedule_pair,
            "gait_schedule_mode": gait_schedule_mode,
            "primitive_id": primitive_id,
            "primitive_intensity": intensity,
            "gait_phase": gait_phase,
            "action_history": action_history,
            "observation_history": observation_history,
            "latency_steps": latency_steps,
            "motor_strength": motor_strength,
            "observation_noise_std": observation_noise_std,
            # Reset observation noise and the first step's stochastic contact/
            # observation streams must never consume the same JAX key.
            "rng": step_rng,
            # Not named `steps`: brax's EpisodeWrapper owns that key and adds
            # `action_repeat` to it, so an env counter under the same name would
            # advance twice per control step and end episodes at half length.
            # The direct rollout path uses no brax wrappers and needs its own.
            "control_steps": jnp.array(0, dtype=jnp.int32),
            # Which bank member this episode is running on.  Constant 0 for a
            # single-terrain run; redrawn by every reset on a mixed run, and
            # logged so a rollout's realized terrain sequence is recoverable.
            "terrain_index": terrain_index,
        }
        if self.config.deployment_controller_enabled:
            # The first controller trace is the physically meaningful no-action
            # trace and gives reset the exact shapes/dtypes that step records.
            info.update(apply_action_filter_jax(previous_action, previous_action, self._deployment_controller))
        return State(pipeline_state, obs, zero, zero, metrics, info)

    def _waypoint_velocity_command(self, qpos: jax.Array, target_xy: jax.Array) -> jax.Array:
        """Convert a sampled world-space waypoint to a causal body command."""
        delta = target_xy - qpos[:2]
        distance = jnp.linalg.norm(delta)
        yaw = 2.0 * jnp.arctan2(qpos[6], qpos[3])
        target_heading = jnp.arctan2(delta[1], delta[0])
        heading_error = jnp.arctan2(
            jnp.sin(target_heading - yaw), jnp.cos(target_heading - yaw)
        )
        speed = 0.5 * (
            self.config.command_range.forward_min
            + self.config.command_range.forward_max
        )
        forward = jnp.clip(speed * jnp.cos(heading_error), 0.0, speed)
        lateral = jnp.clip(
            speed * jnp.sin(heading_error),
            -self.config.command_range.lateral_max,
            self.config.command_range.lateral_max,
        )
        yaw_rate = jnp.clip(
            1.5 * heading_error,
            -self.config.command_range.yaw_rate_max,
            self.config.command_range.yaw_rate_max,
        )
        command = jnp.asarray([forward, lateral, yaw_rate], dtype=jnp.float32)
        return jnp.where(distance <= 0.25, jnp.zeros_like(command), command)

    def step(self, state: State, action: jax.Array) -> State:
        pipeline_state0 = state.pipeline_state
        commanded_action = jnp.clip(action, -1.0, 1.0)
        if not self.config.deployment_controller_enabled:
            commanded_action = commanded_action * self.config.policy_action_scale
        action_history = jnp.concatenate(
            (state.info["action_history"][1:], commanded_action[None, :]),
            axis=0,
        )
        latency_index = self._max_action_latency_steps - state.info["latency_steps"]
        residual_action = action_history[latency_index]
        gait_offsets = self._gait_prior_offsets(
            state.info["gait_phase"], state.info["gait_private_leg_phases"]
        )
        action = jnp.where(
            self.config.use_gait_prior,
            jnp.clip(residual_action + gait_offsets, -1.0, 1.0),
            # The deployment controller is applied below, after latency and any
            # gait prior; ``applied_action`` does not exist yet at this point.
            residual_action,
        )
        # A single disabled joint is not zeroed here: disabled_joint_index is a
        # limp, zero-force actuator set at construction, so its policy command
        # stays in the observation trace.
        if self.config.disabled_leg is not None:
            action = action.at[self._disabled_leg_joint_indices].set(0.0)
        if self.config.deployment_controller_enabled:
            trace = apply_action_filter_jax(
                action,
                state.info["previous_action"],
                self._deployment_controller,
            )
            applied_action = trace["slew_limited_action"]
            controls = self._home_ctrl.at[self._actuator_ids].set(trace["final_joint_target"])
        else:
            applied_action = action
            physical_action = action * self._canonical_signs
            controls = self._home_ctrl.at[self._actuator_ids].set(
                jnp.clip(
                    self._home_ctrl[self._actuator_ids]
                    + self._action_half_ranges * physical_action,
                    self.sys.actuator.ctrl_range[self._actuator_ids, 0],
                    self.sys.actuator.ctrl_range[self._actuator_ids, 1],
                )
            )
        pipeline_state = self._pipeline_step_on_terrain(
            state.info["terrain_index"], pipeline_state0, controls
        )
        gait_phase = (
            state.info["gait_phase"]
            + 2.0 * jnp.pi * self.config.gait_prior_frequency_hz * self.dt
        ) % (2.0 * jnp.pi)

        contact_rng, noise_rng, next_rng = jax.random.split(state.info["rng"], 3)
        contacts, contact_filtered_force, contact_estimator_current, contact_estimator_history = (
            update_contact_estimate_jax(
                self._foot_normal_force_estimate(pipeline_state),
                state.info["contact_filtered_force"],
                state.info["contact_estimator_current"],
                state.info["contact_estimator_history"],
                self._runtime_contact_estimator,
                contact_rng,
            )
        )
        previous_contacts = state.info["previous_contacts"]
        newly_landed = contacts * (1.0 - previous_contacts)
        landed_air_time = newly_landed * state.info["air_time"]
        air_time = jnp.where(contacts > 0.5, 0.0, state.info["air_time"] + self.dt)

        components = self._diagnostics(
            pipeline_state,
            pipeline_state0,
            applied_action,
            state.info["previous_applied_action"],
            state.info["command"],
            landed_air_time,
            contacts,
            previous_contacts,
            state.info["terrain_index"],
        )
        components["primitive_id"] = state.info["primitive_id"].astype(jnp.float32)
        components["primitive_intensity"] = state.info["primitive_intensity"]
        gait_contact_history = jnp.concatenate(
            (state.info["gait_contact_history"][1:], contacts[None, :]), axis=0
        )
        components.update(
            self._gait_components(gait_contact_history, state.info["gait_command"])
        )
        reward = self._reward_from_components(components)
        gravity = self._gravity_in_trunk_frame(pipeline_state)
        trunk_clearance = self._trunk_clearance(
            pipeline_state, state.info["terrain_index"]
        )
        finite = jnp.all(jnp.isfinite(pipeline_state.q)) & jnp.all(
            jnp.isfinite(pipeline_state.qd)
        ) & jnp.isfinite(reward)
        fallen = (trunk_clearance < self._fall_clearance) | (gravity[2] > -0.4)
        done = jnp.where(
            finite & ~(fallen & self.config.terminate_on_fall),
            0.0,
            1.0,
        )
        reward = reward - jnp.where(
            fallen
            & self.config.terminate_on_fall
            & (
                (self.config.reward_config.reward_profile == FULL_REWARD_PROFILE)
                | (
                    self.config.reward_config.reward_profile
                    == CHALLENGE_REWARD_PROFILE
                )
            ),
            self.config.reward_config.fall_penalty,
            0.0,
        )
        current_world_linear = pipeline_state.xd.vel[self._trunk_link_index]
        previous_world_linear = pipeline_state0.xd.vel[self._trunk_link_index]
        gravity = self._gravity_in_trunk_frame(pipeline_state)
        normalized_specific_force = (
            math.inv_rotate(
                (current_world_linear - previous_world_linear) / self.dt / 9.81,
                pipeline_state.x.rot[self._trunk_link_index],
            )
            - gravity
        )
        next_gait_command, next_gait_leg_phases = self._scheduled_gait_command(
            state.info["control_steps"] + 1,
            state.info["gait_command"],
            state.info["gait_private_leg_phases"],
            state.info["gait_schedule_pair"],
            state.info["gait_schedule_mode"],
        )
        next_command = (
            self._waypoint_velocity_command(
                pipeline_state.q, state.info["waypoint_target_xy"]
            )
            if (
                self.config.randomized_waypoint_training
                or self.config.fixed_waypoint_training
            )
            else state.info["command"]
        )
        observation_frame = self._get_obs(
            pipeline_state,
            applied_action if self.config.deployment_controller_enabled else residual_action,
            next_command,
            gait_phase,
            state.info["primitive_id"],
            state.info["primitive_intensity"],
            contacts,
            normalized_specific_force,
            state.info["observation_noise_std"],
            noise_rng,
            next_gait_command,
            state.info["terrain_index"],
        )
        observation_history = jnp.concatenate(
            (state.info["observation_history"][1:], observation_frame[None, :, :]),
            axis=0,
        )
        obs = self._flatten_observation_history(observation_history)
        reward = jnp.nan_to_num(
            reward,
            nan=-self.config.reward_config.fall_penalty,
            posinf=self.config.reward_clip_max,
            neginf=self.config.reward_clip_min,
        )
        reward = jnp.clip(
            reward,
            self.config.reward_clip_min,
            self.config.reward_clip_max,
        )
        metrics = dict(state.metrics)
        metrics.update(components)
        metrics["reward"] = reward
        metrics["terminated_by_fall"] = fallen.astype(jnp.float32)
        metrics["numerical_divergence"] = (~finite).astype(jnp.float32)
        if set(metrics) != set(ROLLOUT_METRIC_KEYS):
            raise AssertionError(
                "MJX reset/step metric trees diverged: "
                f"missing={set(ROLLOUT_METRIC_KEYS) - set(metrics)}, "
                f"unexpected={set(metrics) - set(ROLLOUT_METRIC_KEYS)}"
            )
        if self.config.deployment_controller_enabled:
            controller_info = {
                "raw_normalized_action": trace["raw_normalized_action"],
                "scaled_action": trace["scaled_action"],
                "magnitude_clipped_action": trace["magnitude_clipped_action"],
                "slew_limited_action": trace["slew_limited_action"],
                "previous_applied_action": trace["previous_applied_action"],
                "final_joint_target": trace["final_joint_target"],
                "filter_active_per_joint": trace["filter_active_per_joint"],
                "maximum_filter_correction": trace["maximum_filter_correction"],
            }
        else:
            controller_info = {}
        info = {
            **state.info,
            "previous_action": applied_action if self.config.deployment_controller_enabled else residual_action,
            "command": next_command,
            "previous_contacts": contacts,
            "contact_filtered_force": contact_filtered_force,
            "contact_estimator_current": contact_estimator_current,
            "contact_estimator_history": contact_estimator_history,
            "gait_contact_history": gait_contact_history,
            "air_time": air_time,
            "gait_phase": gait_phase,
            "gait_command": next_gait_command,
            "gait_private_leg_phases": next_gait_leg_phases,
            "action_history": action_history,
            "observation_history": observation_history,
            "rng": next_rng,
            "control_steps": state.info["control_steps"] + 1,
            **controller_info,
            # Kept separate from the observation's ``previous_action``: the
            # reward must compare motor commands, while a gait-prior policy
            # observes its own previous residual.
            "previous_applied_action": applied_action,
        }
        return state.replace(
            pipeline_state=pipeline_state,
            obs=obs,
            reward=reward,
            done=done,
            metrics=metrics,
            info=info,
        )

    def _scheduled_gait_command(
        self,
        step: jax.Array,
        current: jax.Array,
        current_leg_phases: jax.Array,
        pair: jax.Array,
        mode: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Return the next sampled point on a physically realizable phase path."""
        start = int(round(self.config.gait_transition_start_fraction * self._episode_control_steps))
        duration = max(
            1,
            int(round(self.config.gait_transition_duration_fraction * self._episode_control_steps)),
        )
        progress = jnp.clip((step - start) / float(duration), 0.0, 1.0)
        index = jnp.rint(progress * (self.config.gait_transition_bins - 1)).astype(jnp.int32)
        safe_pair = jnp.maximum(pair, 0)
        scheduled = self._gait_schedule_table[safe_pair, index]
        scheduled_leg_phases = self._gait_schedule_leg_phase_table[safe_pair, index]
        return (
            jnp.where(mode == 2, scheduled, current),
            jnp.where(mode == 2, scheduled_leg_phases, current_leg_phases),
        )

    def set_gait_command(
        self, state: State, gait_command: jax.Array, gait_leg_phases: jax.Array
    ) -> State:
        """Set a gait command without resetting physics, for transition tests."""
        if self.config.task != "gait":
            raise ValueError("set_gait_command is only valid for the gait task")
        command = jnp.asarray(gait_command, dtype=jnp.float32)
        leg_phases = jnp.asarray(gait_leg_phases, dtype=jnp.float32)
        if leg_phases.shape != (len(FOOT_NAMES),):
            raise ValueError("private gait leg-phase command must have four entries")
        history = state.info["observation_history"].at[-1, :, -GAIT_COMMAND_COLUMNS:].set(
            command[None, :]
        )
        info = {
            **state.info,
            "gait_command": command,
            "gait_private_leg_phases": leg_phases,
            "gait_schedule_mode": jnp.asarray(0, dtype=jnp.int32),
            "gait_schedule_pair": jnp.asarray(-1, dtype=jnp.int32),
            "observation_history": history,
        }
        return state.replace(obs=self._flatten_observation_history(history), info=info)

    @property
    def observation_size(self) -> int:
        return len(JOINT_NAMES) * self.observation_dimension

    @property
    def action_size(self) -> int:
        return len(JOINT_NAMES)

    @property
    def observation_dimension(self) -> int:
        return self.frame_observation_dimension * self.config.observation_history_steps

    @property
    def frame_observation_dimension(self) -> int:
        if self.config.task == "primitive":
            # per joint: q, qd, previous action, base velocity, gravity,
            # phase clock, primitive one-hot, intensity.
            return 3 + 3 + 3 + 2 + self.config.number_of_primitives + 1
        return (
            len(OBSERVATION_NAMES)
            + (3 if self.config.include_angular_velocity else 0)
            + (3 if self.config.include_linear_acceleration else 0)
            + (1 if self.config.include_contacts else 0)
            # The gait frame is the velocity frame with the commanded gait
            # coordinate appended, so a velocity checkpoint's column meanings are
            # an exact prefix of a gait checkpoint's.
            + (GAIT_COMMAND_COLUMNS if self.config.task == "gait" else 0)
            + self.exteroception_dimension
        )

    @property
    def exteroception_dimension(self) -> int:
        if self.config.exteroception_mode == "blind":
            return 0
        return 11 + (15 if self.config.exteroception_mode == "planar_height" else 0)

    def _contact_agreement(self, contacts: jax.Array) -> jax.Array:
        """Six-edge agreement signal: +1 where two feet share a contact state.

        At any instant of a pure two-beat gait this equals that gait's phase
        coherence pattern exactly (in a trot the diagonal feet always share a
        state and the lateral feet never do), so the environment can reward a
        commanded gait with no phase estimate, no history, and no clock. The numpy
        twin lives in ``policies.gait_command.contact_agreement_signal`` and
        ``tests/test_gait_command.py`` holds the two together.
        """
        binary = (contacts > 0.5).astype(jnp.float32)
        difference = jnp.abs(
            binary[self._gait_edge_sources] - binary[self._gait_edge_targets]
        )
        return 1.0 - 2.0 * difference

    def _gait_components(
        self, contact_history: jax.Array, gait_command: jax.Array
    ) -> dict[str, jax.Array]:
        """Reward and diagnostics for the commanded gait coordinate.

        The comparison happens on the gait plane and a causal history. A static
        diagonal/lateral partition, permanent all-contact/all-air, or flicker
        without every foot cycling scores zero. The numpy twin is
        ``policies.gait_command.temporal_gait_reward``.
        """
        temporal = temporal_gait_components_jax(
            contact_history,
            gait_command,
            self._gait_solver,
            scale=self.config.gait_match_scale,
            minimum_transitions_per_foot=2,
            maximum_transitions_per_foot=self.config.gait_max_transitions_per_window,
        )
        executed = temporal["executed_coordinates"]
        # Select rather than scale by an `active` factor.  The task is known at
        # trace time, so branch in Python and emit exact zeros for velocity
        # policies.  Undefined gait directions use the finite worst-case error
        # 2.0; their reward stays zero through the cycling/direction gates.
        # Keep every key a literal in the single returned dict below:
        # `tests/test_mjx_state_tree_parity.py` reads the keys from the source
        # text, and a `**splat` would hide them.
        if self.config.task == "gait":
            match_reward = temporal["reward"]
            coordinate_error = temporal["coordinate_error"]
            cycling_score = temporal["cycling_score"]
        else:
            inactive = jnp.zeros_like(temporal["reward"])
            match_reward = coordinate_error = cycling_score = inactive
        return {
            "gait_match_reward": match_reward,
            "gait_coordinate_error": coordinate_error,
            "gait_cycling_score": cycling_score,
            "gait_executed_trot": executed[0],
            "gait_executed_pace": executed[1],
            "gait_executed_bound": executed[2],
            "gait_command_trot": gait_command[0],
            "gait_command_pace": gait_command[1],
            "gait_command_bound": gait_command[2],
        }

    def observation_matrix(self, flat_obs: jax.Array) -> jax.Array:
        return flat_obs.reshape((len(JOINT_NAMES), self.observation_dimension))

    def _flatten_observation_history(self, history: jax.Array) -> jax.Array:
        # joint-major history keeps every structured-policy node contiguous.
        return jnp.transpose(history, (1, 0, 2)).reshape((-1,))

    @staticmethod
    def _sample_float_range(
        rng: jax.Array,
        lower: float | None,
        upper: float | None,
        default: float,
    ) -> jax.Array:
        if lower is None or upper is None:
            return jnp.asarray(default, dtype=jnp.float32)
        return jax.random.uniform(
            rng, (), minval=float(lower), maxval=float(upper), dtype=jnp.float32
        )

    @staticmethod
    def _sample_int_range(
        rng: jax.Array,
        lower: int | None,
        upper: int | None,
        default: int,
    ) -> jax.Array:
        if lower is None or upper is None:
            return jnp.asarray(default, dtype=jnp.int32)
        return jax.random.randint(
            rng,
            (),
            minval=int(lower),
            maxval=int(upper) + 1,
            dtype=jnp.int32,
        )

    def _sample_command(self, rng: jax.Array) -> jax.Array:
        command_range = self.config.command_range
        rng_zero, rng_forward, rng_lateral, rng_yaw, rng_mode = jax.random.split(rng, 5)
        forward = jax.random.uniform(
            rng_forward,
            (),
            minval=command_range.forward_min,
            maxval=command_range.forward_max,
        )
        lateral = jax.random.uniform(
            rng_lateral,
            (),
            minval=-command_range.lateral_max,
            maxval=command_range.lateral_max,
        )
        yaw = jax.random.uniform(
            rng_yaw,
            (),
            minval=-command_range.yaw_rate_max,
            maxval=command_range.yaw_rate_max,
        )
        weights = jnp.asarray(command_range.command_mode_weights, dtype=jnp.float32)
        mode = jax.random.categorical(rng_mode, jnp.log(jnp.maximum(weights, 1e-30)))
        # 0 forward-only, 1 turn-in-place, 2 arc, 3 blended twist.
        command = jnp.asarray(
            [
                jnp.where(mode == 1, 0.0, forward),
                jnp.where(mode == 3, lateral, 0.0),
                jnp.where((mode == 1) | (mode == 2) | (mode == 3), yaw, 0.0),
            ],
            dtype=jnp.float32,
        )
        return jnp.where(
            jax.random.uniform(rng_zero, ()) < command_range.zero_command_probability,
            jnp.zeros(3, dtype=jnp.float32),
            command,
        )

    def _sample_primitive_command(
        self, rng: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        primitive_rng, intensity_rng = jax.random.split(rng)
        primitive_id = jax.random.randint(
            primitive_rng,
            (),
            minval=0,
            maxval=self.config.number_of_primitives,
            dtype=jnp.int32,
        )
        intensity = jax.random.uniform(
            intensity_rng,
            (),
            minval=self.config.primitive_intensity_min,
            maxval=self.config.primitive_intensity_max,
        )
        return primitive_id, intensity, self._primitive_command(primitive_id, intensity)

    def _primitive_command(self, primitive_id: jax.Array, intensity: jax.Array) -> jax.Array:
        intensity = jnp.clip(intensity, 0.0, 1.0)
        commands = jnp.stack(
            [
                jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32),
                jnp.asarray([0.25 + 0.65 * intensity, 0.0, 0.0], dtype=jnp.float32),
                jnp.asarray([0.15 * intensity, 0.0, 0.25 + 0.45 * intensity], dtype=jnp.float32),
                jnp.asarray([0.15 * intensity, 0.0, -(0.25 + 0.45 * intensity)], dtype=jnp.float32),
            ],
            axis=0,
        )
        primitive_id = jnp.clip(primitive_id, 0, self.config.number_of_primitives - 1)
        return commands[primitive_id]

    def _gait_prior_offsets(
        self, gait_phase: jax.Array, gait_leg_phases: jax.Array | None = None
    ) -> jax.Array:
        if self.config.task == "gait":
            if gait_leg_phases is None:
                raise ValueError("gait-task CPG requires an explicit private leg-phase command")
            leg_phase = jnp.repeat(jnp.asarray(gait_leg_phases, dtype=jnp.float32), 3)
        else:
            leg_phase = self._leg_phase
        phase = gait_phase + leg_phase
        if self.config.task == "gait":
            # Exact JAX realization of CoupledOscillatorCPG.actions using the
            # command object's private canonical leg phases. The learned policy
            # still sees only the three-coordinate gait command in _get_obs.
            return jnp.clip(
                self.config.gait_prior_amplitude_scale
                * self._cpg_joint_sign
                * self._cpg_part_amplitude
                * jnp.sin(phase + self._cpg_part_phase),
                -1.0,
                1.0,
            )
        thigh = (
            self.config.gait_prior_thigh_amplitude
            * jnp.sin(phase)
            * self._thigh_mask
        )
        calf = (
            -self.config.gait_prior_calf_amplitude
            * jnp.maximum(jnp.cos(phase), 0.0)
            * self._calf_mask
        )
        return thigh + calf

    def _get_obs(
        self,
        pipeline_state,
        previous_action: jax.Array,
        command: jax.Array,
        gait_phase: jax.Array,
        primitive_id: jax.Array,
        intensity: jax.Array,
        contacts: jax.Array,
        normalized_specific_force: jax.Array,
        observation_noise_std: jax.Array,
        noise_rng: jax.Array,
        gait_command: jax.Array | None = None,
        terrain_index: jax.Array | None = None,
    ) -> jax.Array:
        """Build one policy observation frame.

        ``previous_action`` is the policy's own previous output for
        non-deployment runs. In a gait-prior residual controller it therefore
        remains the residual, not the post-prior motor command; this preserves
        the gait observation/checkpoint contract. The reward separately tracks
        ``previous_applied_action`` for its applied-command rate cost.
        """
        joint_positions = pipeline_state.q[self._qpos_indices]
        joint_velocities = pipeline_state.qd[self._qvel_indices]
        normalized_joint_positions = (
            (joint_positions - self._home_joint_positions)
            * self._canonical_signs
            / self._action_half_ranges
        )
        normalized_joint_velocities = (
            joint_velocities * self._canonical_signs / 12.0
        )
        base_linear, base_angular = self._body_velocity(pipeline_state)
        gravity = self._gravity_in_trunk_frame(pipeline_state)
        phase_sin = jnp.where(self.config.phase_clock_observed, jnp.sin(gait_phase), 0.0)
        phase_cos = jnp.where(self.config.phase_clock_observed, jnp.cos(gait_phase), 0.0)
        if self.config.task == "primitive":
            primitive_one_hot = jax.nn.one_hot(
                primitive_id,
                self.config.number_of_primitives,
                dtype=jnp.float32,
            )
            shared = jnp.concatenate(
                [
                    jnp.asarray(
                        [
                            base_linear[0],
                            base_linear[1],
                            base_linear[2],
                            gravity[0],
                            gravity[1],
                            gravity[2],
                            phase_sin,
                            phase_cos,
                        ],
                        dtype=jnp.float32,
                    ),
                    primitive_one_hot,
                    jnp.asarray([intensity], dtype=jnp.float32),
                ],
                axis=0,
            )
        else:
            pieces = [command, base_linear]
            if self.config.include_angular_velocity:
                pieces.append(base_angular)
            if self.config.include_linear_acceleration:
                pieces.append(normalized_specific_force)
            pieces.append(gravity)
            if self.config.include_contacts:
                joint_contacts = jnp.repeat(contacts, 3)
            pieces.append(jnp.asarray([phase_sin, phase_cos], dtype=jnp.float32))
            if self.config.task == "gait":
                pieces.append(
                    jnp.zeros((GAIT_COMMAND_COLUMNS,), dtype=jnp.float32)
                    if gait_command is None
                    else jnp.asarray(gait_command, dtype=jnp.float32)
                )
            shared = jnp.concatenate(pieces, axis=0).astype(jnp.float32)
        shared_per_joint = jnp.tile(shared[None, :], (len(JOINT_NAMES), 1))
        per_joint_parts = [
            normalized_joint_positions[:, None],
            normalized_joint_velocities[:, None],
            previous_action[:, None],
        ]
        if self.config.task in {"velocity", "gait"} and self.config.include_contacts:
            # The contact estimate sits immediately before the two always-zero
            # clock columns, and the gait command (if any) trails them, so the
            # velocity layout stays an exact prefix of the gait layout.
            trailing = 2 + (GAIT_COMMAND_COLUMNS if self.config.task == "gait" else 0)
            per_joint_parts.extend(
                [
                    shared_per_joint[:, :-trailing],
                    joint_contacts[:, None],
                    shared_per_joint[:, -trailing:],
                ]
            )
        else:
            per_joint_parts.append(shared_per_joint)
        per_joint = jnp.concatenate(per_joint_parts, axis=-1)
        if self.exteroception_dimension:
            exteroception = self._exteroception(
                pipeline_state, command, noise_rng, terrain_index
            )
            per_joint = jnp.concatenate(
                (per_joint, jnp.tile(exteroception[None, :], (len(JOINT_NAMES), 1))),
                axis=-1,
            )
        mode_mask = jnp.asarray(
            observation_mask(
                self.config.task,
                self.frame_observation_dimension,
                self.config.observation_mode,
            )
        )
        per_joint = per_joint * mode_mask[None, :]
        noise = jax.random.normal(noise_rng, per_joint.shape) * observation_noise_std
        noise_mask = jnp.asarray(
            sensor_noise_mask(self.config.task, self.frame_observation_dimension)
        ) * mode_mask
        per_joint = per_joint + noise * noise_mask[None, :]
        clip = self.config.observation_clip
        per_joint = jnp.nan_to_num(per_joint, nan=0.0, posinf=clip, neginf=-clip)
        return jnp.clip(per_joint, -clip, clip)

    def _exteroception(
        self,
        pipeline_state,
        command: jax.Array,
        rng: jax.Array,
        terrain_index: jax.Array | None = None,
    ) -> jax.Array:
        """Analytic v1 ray fan over static challenge boxes and terrain heights.

        Every geometric constant is read from ``EXTEROCEPTION_SPEC`` (the
        ``holo-exteroception-v1`` contract) rather than written as a literal, so
        the fan cannot drift from the contract while ``contract_sha256`` still
        validates; see ``holo.course.sensing.ray_plane_height_m``.
        """
        spec = EXTEROCEPTION_SPEC
        trunk_position = pipeline_state.x.pos[self._trunk_link_index]
        trunk_rotation = pipeline_state.x.rot[self._trunk_link_index]
        forward_world = math.rotate(jnp.asarray([1.0, 0.0, 0.0]), trunk_rotation)
        body_heading = jnp.arctan2(forward_world[1], forward_world[0])
        planar_norm = jnp.linalg.norm(command[:2])
        command_offset = jnp.where(
            planar_norm > 1e-6, jnp.arctan2(command[1], command[0]), 0.0
        )
        half_fov = jnp.deg2rad(spec.field_of_view_degrees / 2.0)
        angles = body_heading + command_offset + jnp.linspace(
            -half_fov, half_fov, spec.ray_count
        )
        directions = jnp.stack((jnp.cos(angles), jnp.sin(angles)), axis=-1)
        origin = trunk_position[:2]
        maximum_range = spec.maximum_range_m
        # Support height under the trunk, in world z: 0.0 on the flat C1-C4
        # courses, the terrain surface on a C5 heightfield.  ``_terrain_clearance``
        # returns signed distance below the surface, hence the negation, matching
        # how the height grid below queries the same function.
        support_height = -self._terrain_clearance(
            jnp.array([trunk_position[0], trunk_position[1], 0.0]), terrain_index
        )
        cast_height = ray_plane_height_m(support_height, spec)
        if self._applied_terrain.profile.uses_heightfield:
            profile = self._applied_terrain.profile
            terrain_distances = jnp.linspace(
                maximum_range / spec.terrain_ray_samples,
                maximum_range,
                spec.terrain_ray_samples,
            )
            terrain_xy = (
                origin[None, None, :]
                + directions[:, None, :] * terrain_distances[None, :, None]
            )
            terrain_query = jnp.concatenate(
                (
                    terrain_xy,
                    jnp.zeros(
                        (*terrain_xy.shape[:-1], 1), dtype=terrain_xy.dtype
                    ),
                ),
                axis=-1,
            )
            terrain_heights = -jax.vmap(
                jax.vmap(lambda point: self._terrain_clearance(point, terrain_index))
            )(terrain_query)
            terrain_in_bounds = (
                (jnp.abs(terrain_xy[..., 0]) <= profile.horizontal_radius_x_m)
                & (jnp.abs(terrain_xy[..., 1]) <= profile.horizontal_radius_y_m)
            )
            terrain_hits = terrain_in_bounds & (terrain_heights >= cast_height)
            terrain_hit_distances = jnp.min(
                jnp.where(
                    terrain_hits,
                    terrain_distances[None, :],
                    maximum_range,
                ),
                axis=1,
            )
        else:
            # The flat C1-C4 plane is everywhere below its support+cast-height
            # ray, so compile out the 11x128 terrain scan entirely.
            terrain_hit_distances = jnp.full(
                (spec.ray_count,), maximum_range, dtype=jnp.float32
            )
        if self._exteroception_box_centers.shape[0]:
            lower = self._exteroception_box_centers - self._exteroception_box_half_sizes
            upper = self._exteroception_box_centers + self._exteroception_box_half_sizes
            safe_direction = jnp.where(
                jnp.abs(directions[:, None, :]) < 1e-8,
                jnp.sign(directions[:, None, :]) * 1e-8 + 1e-8,
                directions[:, None, :],
            )
            first = (lower[None, :, :] - origin[None, None, :]) / safe_direction
            second = (upper[None, :, :] - origin[None, None, :]) / safe_direction
            near = jnp.max(jnp.minimum(first, second), axis=-1)
            far = jnp.min(jnp.maximum(first, second), axis=-1)
            valid = (
                (far >= jnp.maximum(near, 0.0))
                & (self._exteroception_box_bottoms[None, :] <= cast_height)
                & (self._exteroception_box_tops[None, :] >= cast_height)
            )
            box_distances = jnp.min(
                jnp.where(valid, jnp.maximum(near, 0.0), maximum_range), axis=1
            )
        else:
            box_distances = jnp.full(
                (spec.ray_count,), maximum_range, dtype=jnp.float32
            )
        distances = jnp.minimum(box_distances, terrain_hit_distances)
        noise_rng, dropout_rng, height_noise_rng, height_dropout_rng = (
            jax.random.split(rng, 4)
        )
        distances = distances + jax.random.normal(
            noise_rng, (spec.ray_count,)
        ) * self.config.exteroception_range_noise_std_m
        dropped = (
            jax.random.uniform(dropout_rng, (spec.ray_count,))
            < self.config.exteroception_dropout_probability
        )
        planar = jnp.clip(
            jnp.where(dropped, maximum_range, distances) / maximum_range, 0.0, 1.0
        )
        if self.config.exteroception_mode != "planar_height":
            return planar
        forward_distances = jnp.linspace(
            HEIGHT_GRID_NEAR_M, HEIGHT_GRID_FAR_M, spec.height_grid_rows
        )
        lateral_distances = jnp.linspace(
            -HEIGHT_GRID_HALF_WIDTH_M, HEIGHT_GRID_HALF_WIDTH_M, spec.height_grid_columns
        )
        grid_forward, grid_lateral = jnp.meshgrid(
            forward_distances, lateral_distances, indexing="ij"
        )
        cosine, sine = jnp.cos(body_heading + command_offset), jnp.sin(body_heading + command_offset)
        x = trunk_position[0] + cosine * grid_forward - sine * grid_lateral
        y = trunk_position[1] + sine * grid_forward + cosine * grid_lateral
        # Stacking the ravelled components gives the [cells, xyz] query directly.
        query = jnp.stack(
            (x.ravel(), y.ravel(), jnp.zeros_like(x).ravel()), axis=-1
        )
        terrain_height = -jax.vmap(self._terrain_clearance)(query)
        # Standing obstacles are separate box geoms, not part of the terrain
        # surface, so ``_terrain_clearance`` alone cannot see them; on the flat
        # C1-C4 courses every grid cell would read -trunk_z and the grid would
        # carry no obstacle information.  The elevation at a cell is therefore
        # the higher of the terrain surface and the top of any sight box whose
        # footprint contains the query point.
        if self._exteroception_box_centers.shape[0]:
            offsets = jnp.abs(
                query[:, None, :2] - self._exteroception_box_centers[None, :, :]
            )
            inside = jnp.all(offsets <= self._exteroception_box_half_sizes[None, :, :], axis=-1)
            box_top = jnp.max(
                jnp.where(inside, self._exteroception_box_tops[None, :], -jnp.inf), axis=1
            )
            surface = jnp.maximum(
                terrain_height, jnp.where(jnp.any(inside, axis=1), box_top, terrain_height)
            )
        else:
            surface = terrain_height
        height_values = surface - trunk_position[2]
        height_values = height_values + jax.random.normal(
            height_noise_rng, height_values.shape
        ) * spec.height_grid_noise_std_m
        height_dropped = (
            jax.random.uniform(height_dropout_rng, height_values.shape)
            < spec.height_grid_dropout_probability
        )
        # Zero is the missing-cell sentinel: local trunk-height level.
        height_values = jnp.clip(
            jnp.where(height_dropped, 0.0, height_values), -1.0, 1.0
        )
        return jnp.concatenate((planar, height_values), axis=0)

    def _body_velocity(self, pipeline_state) -> tuple[jax.Array, jax.Array]:
        trunk = self._trunk_link_index
        quat = pipeline_state.x.rot[trunk]
        linear = math.inv_rotate(pipeline_state.xd.vel[trunk], quat)
        angular = math.inv_rotate(pipeline_state.xd.ang[trunk], quat)
        return linear, angular

    def _gravity_in_trunk_frame(self, pipeline_state) -> jax.Array:
        quat = pipeline_state.x.rot[self._trunk_link_index]
        return math.inv_rotate(self._gravity_world, quat)

    def _terrain_clearance(
        self, position: jax.Array, terrain_index: jax.Array | None = None
    ) -> jax.Array:
        """Signed height of ``position`` above the terrain surface.

        ``terrain_index`` selects the bank member for a mixed-terrain run. It is
        required whenever a bank is present: without it this analytic query
        would describe the structure donor's terrain while the simulation ran a
        different one, silently corrupting fall detection, clearance rewards and
        the sighted ray fan on most episodes.
        """
        if not self._applied_terrain.profile.uses_heightfield:
            return jnp.dot(self._terrain_normal, position)
        if self._terrain_bank is not None and terrain_index is None:
            raise ValueError(
                "a mixed-terrain environment must pass terrain_index into "
                "_terrain_clearance; querying the donor terrain would misreport "
                "clearance and exteroception on every non-donor episode"
            )
        profile = self._applied_terrain.profile
        columns = self._applied_terrain.columns
        rows = self._applied_terrain.rows
        u = jnp.clip(
            (position[0] / profile.horizontal_radius_x_m + 1.0) * 0.5,
            0.0,
            1.0,
        ) * (columns - 1)
        v = jnp.clip(
            (position[1] / profile.horizontal_radius_y_m + 1.0) * 0.5,
            0.0,
            1.0,
        ) * (rows - 1)
        left = jnp.floor(u).astype(jnp.int32)
        lower = jnp.floor(v).astype(jnp.int32)
        right = jnp.minimum(left + 1, columns - 1)
        upper = jnp.minimum(lower + 1, rows - 1)
        du = u - left.astype(u.dtype)
        dv = v - lower.astype(v.dtype)
        if self._terrain_bank is None:
            heights = self._terrain_height_data
            center = self._terrain_center_height
        else:
            heights = self._terrain_bank_height_data[terrain_index]
            center = self._terrain_bank_center_height[terrain_index]
        normalized_height = (
            (1.0 - du) * (1.0 - dv) * heights[lower, left]
            + du * (1.0 - dv) * heights[lower, right]
            + (1.0 - du) * dv * heights[upper, left]
            + du * dv * heights[upper, right]
        )
        # Heights are normalized against the terrain's own elevation scale. Under
        # the uniform representation that is the shared bank scale, not the
        # profile's relief; using the relief would under-report C5 terrain
        # heights (hills by 28%, a factor of 0.18/0.25).
        terrain_height = (
            normalized_height * self._terrain_elevation_scale - center
        )
        return position[2] - terrain_height

    def _trunk_clearance(self, pipeline_state, terrain_index=None) -> jax.Array:
        return self._terrain_clearance(
            pipeline_state.x.pos[self._trunk_link_index], terrain_index
        )

    def _foot_contacts(self, pipeline_state) -> jax.Array:
        """Instantaneous force-estimator contact for diagnostics/reset helpers."""
        return (
            self._foot_normal_force_estimate(pipeline_state)
            >= self._contact_estimator.force_on_threshold_n
        ).astype(jnp.float32)

    def _foot_normal_force_estimate(self, pipeline_state) -> jax.Array:
        """Canonical per-foot normal-load estimate, never a foot-height proxy.

        Brax's pipeline state exposes contact penetration but not per-contact
        constraint force.  Convert penetration through a fixed declared normal
        stiffness (10 kN/m); PhysX and hardware supply measured force directly
        before entering the same estimator contract.
        """
        contact = pipeline_state.contact
        support_geom_ids = jnp.concatenate(
            (
                self._floor_geom_ids,
                jnp.asarray(self._challenge_low_bar_geom_ids),
            )
        )
        return foot_support_force_from_contacts(
            contact.geom1,
            contact.geom2,
            contact.dist,
            foot_geom_ids=self._foot_geom_ids,
            support_geom_ids=support_geom_ids,
        )

    def _diagnostics(
        self,
        pipeline_state,
        previous_pipeline_state,
        applied_action: jax.Array,
        previous_applied_action: jax.Array,
        command: jax.Array,
        landed_air_time: jax.Array,
        contacts: jax.Array,
        previous_contacts: jax.Array,
        terrain_index: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        """Return reward components from the physical command actually applied.

        Both action-rate costs compare consecutive post-prior,
        post-controller actions. A gait-prior residual is therefore penalized
        for changes in its motor command, not for the nominal oscillator's
        absolute amplitude.
        """
        config = self.config.reward_config
        linear_velocity, angular_velocity = self._body_velocity(pipeline_state)
        gravity = self._gravity_in_trunk_frame(pipeline_state)
        torques = pipeline_state.actuator_force[self._actuator_ids]
        joint_positions = pipeline_state.q[self._qpos_indices]
        joint_velocities = pipeline_state.qd[self._qvel_indices]
        normalized_joint_velocities = joint_velocities / 12.0
        foot_delta = (
            pipeline_state.geom_xpos[self._foot_geom_ids, :2]
            - previous_pipeline_state.geom_xpos[self._foot_geom_ids, :2]
        )
        foot_speed = jnp.linalg.norm(foot_delta, axis=-1) / self.dt
        # exclude the touchdown sample itself: impact velocity is not stance
        # slip. a foot counts only when it was in contact on consecutive
        # control steps.
        persistent_contacts = contacts * previous_contacts
        contact_count = jnp.maximum(jnp.sum(persistent_contacts), 1.0)
        foot_slip_speed = (
            jnp.sum(foot_speed * persistent_contacts)
            / contact_count
            * (jnp.sum(persistent_contacts) > 0.0)
        )
        linear_velocity = jnp.nan_to_num(linear_velocity, nan=0.0, posinf=20.0, neginf=-20.0)
        angular_velocity = jnp.nan_to_num(angular_velocity, nan=0.0, posinf=20.0, neginf=-20.0)
        torques = jnp.nan_to_num(torques, nan=0.0, posinf=1_000.0, neginf=-1_000.0)
        normalized_joint_velocities = jnp.nan_to_num(
            normalized_joint_velocities, nan=0.0, posinf=100.0, neginf=-100.0
        )
        foot_slip_speed = jnp.nan_to_num(
            foot_slip_speed, nan=0.0, posinf=20.0, neginf=0.0
        )
        joint_range_violation = jnp.mean(
            ((joint_positions < self._joint_lower - 1e-4)
             | (joint_positions > self._joint_upper + 1e-4)).astype(jnp.float32)
        )
        active_actuator_count = jnp.maximum(
            jnp.sum(self._diagnostic_actuator_mask.astype(jnp.float32)), 1.0
        )
        actual_torque_limits = actuator_force_limits_from_range(
            self.sys.actuator_forcerange[self._actuator_ids]
        )
        active_abs_torques = jnp.where(
            self._diagnostic_actuator_mask, jnp.abs(torques), 0.0
        )
        max_torque = jnp.max(active_abs_torques)
        max_joint_velocity = jnp.max(jnp.abs(joint_velocities))
        hardware_torque_feasible = jnp.all(
            jnp.where(
                self._diagnostic_actuator_mask,
                jnp.abs(torques) <= self._hardware_torque_limits,
                True,
            )
        )
        actuator_saturation_fraction = jnp.sum(
            (
                self._diagnostic_actuator_mask
                & (jnp.abs(torques) >= 0.98 * actual_torque_limits)
            ).astype(jnp.float32)
        ) / active_actuator_count
        disabled_actuators_quiet = jnp.all(
            jnp.where(
                self._diagnostic_actuator_mask,
                True,
                jnp.abs(torques) <= 1e-3,
            )
        )
        disabled_actuator_max_abs_force = jnp.max(
            jnp.where(self._diagnostic_actuator_mask, 0.0, jnp.abs(torques))
        )
        actuator_feasible = (
            (joint_range_violation == 0.0)
            & hardware_torque_feasible
            & disabled_actuators_quiet
            & (max_joint_velocity <= self.robot_spec.velocity_limit_rad_s)
        ).astype(jnp.float32)
        linear_error = command[:2] - linear_velocity[:2]
        yaw_error = command[2] - angular_velocity[2]
        twist_error = jnp.asarray(
            [linear_error[0], linear_error[1], yaw_error], dtype=jnp.float32
        )
        normalized_twist_error = twist_error / jnp.asarray(
            SIMPLE_TWIST_ERROR_SCALES, dtype=jnp.float32
        )
        height = jnp.nan_to_num(
            pipeline_state.x.pos[self._trunk_link_index, 2],
            nan=0.0,
            posinf=2.0,
            neginf=-2.0,
        )
        clearance = jnp.nan_to_num(
            self._trunk_clearance(pipeline_state, terrain_index),
            nan=0.0,
            posinf=2.0,
            neginf=-2.0,
        )
        upright_reward = jnp.exp(-config.upright_scale * jnp.dot(gravity[:2], gravity[:2]))
        planar_command = command[:2]
        planar_speed = jnp.linalg.norm(planar_command)
        air_time_reward = jnp.sum(
            jnp.clip(landed_air_time, 0.0, config.target_air_time)
            * (planar_speed > 0.05)
        )

        progress = jnp.dot(linear_velocity[:2], planar_command) / jnp.maximum(
            planar_speed, 1e-6
        )
        command_yaw = command[2]
        # A "hold" command has neither a translation nor a rotation request.  The
        # standing branches below pay only under a hold command; paying them
        # under a moving command would reward a motionless robot.
        moving_command = (planar_speed > 0.05) | (jnp.abs(command_yaw) > 0.05)
        # Signed, not rectified: backward motion is a loss, not zero.  Clipping
        # at zero would pay a body oscillating about a fixed point for the
        # forward half of every cycle without charging the backward half.  The
        # upright factor gates earning forward credit but does not discount a
        # reversal, or falling over backwards would cost less than reversing
        # while upright.
        signed_progress = jnp.clip(progress, -planar_speed, planar_speed) / jnp.maximum(
            planar_speed, 1e-6
        )
        moving_progress = jnp.where(
            signed_progress > 0.0, signed_progress * upright_reward, signed_progress
        )
        standing_progress = jnp.exp(-4.0 * jnp.dot(linear_velocity[:2], linear_velocity[:2]))
        forward_progress_reward = jnp.where(
            planar_speed > 0.05,
            moving_progress,
            jnp.where(moving_command, 0.0, standing_progress),
        )
        yaw_progress = angular_velocity[2] * jnp.sign(command_yaw)
        signed_yaw_progress = (
            jnp.clip(yaw_progress, -jnp.abs(command_yaw), jnp.abs(command_yaw))
            / jnp.maximum(jnp.abs(command_yaw), 1e-6)
        )
        # Match planar progress: posture gates earning correct-way credit, but
        # never discounts wrong-way rotation.  This makes equal and opposite
        # yaw cycles zero-mean while charging a sustained direction error.
        moving_yaw_progress = jnp.where(
            signed_yaw_progress > 0.0,
            signed_yaw_progress * upright_reward,
            signed_yaw_progress,
        )
        standing_yaw_progress = jnp.exp(-4.0 * angular_velocity[2] ** 2)
        yaw_progress_reward = jnp.where(
            jnp.abs(command_yaw) > 0.05,
            moving_yaw_progress,
            # Pay nothing under a moving, non-turning command: holding yaw at
            # zero is already scored by `yaw_tracking_reward`.
            jnp.where(moving_command, 0.0, standing_yaw_progress),
        )
        number_of_contacts = jnp.sum(contacts)

        # --- swing-foot clearance, gated on maintained support ---------------
        # Height of each foot above the terrain beneath it, counted only while
        # that foot is off the ground and saturating at the target.
        #
        # The support gate is essential.  Without it, when all four feet leave
        # the ground every `swing_i` is 1 and every height is large, so a bound
        # or pronk earns the maximum clearance reward for launching the body
        # rather than stepping over anything.  Saturation does not prevent this:
        # it caps how high each foot is credited, not how many are airborne.
        # Requiring at least `clearance_minimum_support_feet` feet in contact
        # makes flight earn exactly zero, so the only way to collect is to raise
        # a foot while the others carry the body, i.e. high stepping.
        _foot_xyz = pipeline_state.geom_xpos[self._foot_geom_ids]
        _ground_z = -jax.vmap(
            lambda point: self._terrain_clearance(point, terrain_index)
        )(_foot_xyz)
        _foot_height = _foot_xyz[:, 2] - _ground_z
        # Swing and support both come from geometric contact, not from
        # `contacts`.  `contacts` is the estimator output (a causal low-pass with
        # hysteresis and one step of latency) and detects lift-off about 2.25
        # control steps late, so gating on it would treat feet as planted early
        # in every air phase and the term would pay for flight.
        # Penetration-derived load is unfiltered and instantaneous.
        _geometric_contact = (
            self._foot_normal_force_estimate(pipeline_state) > 0.0
        ).astype(jnp.float32)
        _swing = 1.0 - _geometric_contact
        _support_maintained = (
            jnp.sum(_geometric_contact) >= config.clearance_minimum_support_feet
        )
        _raw_clearance = jnp.mean(
            _swing
            * jnp.clip(_foot_height, 0.0, config.target_foot_clearance_m)
            / config.target_foot_clearance_m
        )
        foot_clearance_reward = (
            _raw_clearance * _support_maintained * (planar_speed > 0.05)
        )
        # Diagnostic only, never rewarded: the mean height reached by swing feet.
        # It separates "did not lift" from "lifted but still collided", i.e. a
        # reward problem from a geometry problem.
        mean_swing_foot_height_m = jnp.where(
            jnp.sum(_swing) > 0.0,
            jnp.sum(_swing * _foot_height) / jnp.maximum(jnp.sum(_swing), 1e-6),
            0.0,
        )
        # Under any moving command the target is two stance feet.  A three-foot
        # target conflicts with the `MotionQualitySpec` stance-slip cap (0.20):
        # in measured rollouts, gaits with about three feet down met the cap in
        # 0-27% of cases across 0.25-1.00 m/s, against 50-74% for two-foot
        # gaits.  One target for every speed also avoids a speed threshold that a
        # stationary oscillator could exploit.  The hold branch below still
        # targets four feet.
        target_contacts = 2.0
        support_quality_reward = jnp.where(
            moving_command,
            jnp.exp(-1.5 * (number_of_contacts - target_contacts) ** 2),
            jnp.exp(-1.5 * (number_of_contacts - 4.0) ** 2),
        )
        contact_transitions = jnp.sum(jnp.abs(contacts - previous_contacts))
        synchronized_contact_transition_cost = (
            (contact_transitions >= 3.0) & moving_command
        ).astype(jnp.float32)
        flight_indicator = ((number_of_contacts < 0.5) & moving_command).astype(
            jnp.float32
        )
        # Unfiltered flight measurement, reported alongside `flight_indicator`.
        #
        # `flight_indicator` is built from the estimator output `contacts`, which
        # detects lift-off late and touch-down early, so air phases read short
        # and the flight fraction is biased low.  That makes
        # `MotionQualitySpec.maximum_flight_fraction` more permissive than it
        # reads.  `_foot_normal_force_estimate` returns penetration-derived load
        # before that filter, so a positive load is direct geometric contact.
        # The estimator value is what hardware can measure and stays the contract
        # value; this one is the ground truth for measuring the bias.
        geometric_contact_count = jnp.sum(
            (self._foot_normal_force_estimate(pipeline_state) > 0.0).astype(jnp.float32)
        )
        geometric_flight_indicator = (
            (geometric_contact_count < 0.5) & moving_command
        ).astype(jnp.float32)
        body_angular_velocity_cost = jnp.clip(
            jnp.mean(angular_velocity[:2] ** 2), 0.0, self.config.cost_clip
        )
        normalized_posture = (
            joint_positions - self._home_joint_positions
        ) / jnp.maximum(self._action_half_ranges, 1e-6)
        posture_cost = jnp.clip(
            jnp.mean(normalized_posture**2), 0.0, self.config.cost_clip
        )
        contact = pipeline_state.contact
        robot_course_contact = course_collision_contact_mask(
            contact.geom1,
            contact.geom2,
            contact.dist,
            robot_geom_ids=self._robot_geom_ids,
            foot_geom_ids=self._foot_geom_ids,
            obstacle_geom_ids=self._challenge_obstacle_geom_ids,
            boundary_geom_ids=self._challenge_boundary_geom_ids,
            low_bar_geom_ids=self._challenge_low_bar_geom_ids,
        )
        obstacle_contact_cost = jnp.any(robot_course_contact).astype(jnp.float32)
        return {
            "linear_tracking_reward": jnp.exp(
                -config.linear_tracking_scale * jnp.dot(linear_error, linear_error)
            ),
            "forward_progress_reward": forward_progress_reward,
            "yaw_tracking_reward": jnp.exp(-config.yaw_tracking_scale * yaw_error**2),
            "yaw_progress_reward": yaw_progress_reward,
            "upright_reward": upright_reward,
            "height_reward": jnp.exp(
                -config.height_scale
                * (clearance - self._home_trunk_clearance) ** 2
            ),
            "air_time_reward": air_time_reward,
            "foot_clearance_reward": foot_clearance_reward,
            "mean_swing_foot_height_m": mean_swing_foot_height_m,
            "torque_cost": jnp.clip(jnp.mean(torques**2), 0.0, self.config.cost_clip),
            "action_rate_cost": jnp.mean(
                (applied_action - previous_applied_action) ** 2
            ),
            "joint_velocity_cost": jnp.clip(
                jnp.mean(normalized_joint_velocities**2), 0.0, self.config.cost_clip
            ),
            "vertical_velocity_cost": jnp.clip(
                linear_velocity[2] ** 2, 0.0, self.config.cost_clip
            ),
            "yaw_rate_cost": jnp.clip(
                angular_velocity[2] ** 2, 0.0, self.config.cost_clip
            ),
            "simple_twist_tracking_reward": jnp.exp(
                -jnp.mean(normalized_twist_error**2)
            ),
            "simple_upright_reward": jnp.clip(-gravity[2], 0.0, 1.0),
            "normalized_torque_cost": jnp.mean(
                (torques / self._hardware_torque_limits) ** 2
            ),
            "normalized_action_rate_cost": jnp.mean(
                ((applied_action - previous_applied_action) / 2.0) ** 2
            ),
            "trunk_height": height,
            "trunk_clearance": clearance,
            "forward_velocity": linear_velocity[0],
            "lateral_velocity": linear_velocity[1],
            "yaw_rate": angular_velocity[2],
            "command_vx": command[0],
            "command_vy": command[1],
            "command_yaw_rate": command[2],
            "linear_tracking_error": jnp.linalg.norm(linear_error),
            "yaw_tracking_error": jnp.abs(yaw_error),
            "tilt_norm": jnp.linalg.norm(gravity[:2]),
            "tilt_rad": jnp.arctan2(jnp.linalg.norm(gravity[:2]), -gravity[2]),
            "number_of_contacts": jnp.sum(contacts),
            "foot_slip_speed": foot_slip_speed,
            "joint_range_violation_fraction": joint_range_violation,
            "max_abs_torque": max_torque,
            "max_abs_joint_velocity": max_joint_velocity,
            "torque_headroom_fraction": jnp.min(
                jnp.where(
                    self._diagnostic_actuator_mask,
                    1.0 - jnp.abs(torques) / actual_torque_limits,
                    jnp.inf,
                )
            ),
            "hardware_torque_headroom_fraction": jnp.min(
                jnp.where(
                    self._diagnostic_actuator_mask,
                    1.0 - jnp.abs(torques) / self._hardware_torque_limits,
                    jnp.inf,
                )
            ),
            "hardware_torque_feasible": hardware_torque_feasible.astype(jnp.float32),
            "diagnostic_active_actuator_fraction": jnp.mean(
                self._diagnostic_actuator_mask.astype(jnp.float32)
            ),
            "disabled_actuators_quiet": disabled_actuators_quiet.astype(jnp.float32),
            "disabled_actuator_max_abs_force": disabled_actuator_max_abs_force,
            "actual_actuator_force_limit_min": jnp.min(
                jnp.where(self._diagnostic_actuator_mask, actual_torque_limits, jnp.inf)
            ),
            "hardware_torque_limit_min": jnp.min(
                jnp.where(
                    self._diagnostic_actuator_mask,
                    self._hardware_torque_limits,
                    jnp.inf,
                )
            ),
            "actuator_feasible": actuator_feasible,
            "actuator_saturation_fraction": actuator_saturation_fraction,
            "support_quality_reward": support_quality_reward,
            "synchronized_contact_transition_cost": (
                synchronized_contact_transition_cost
            ),
            "body_angular_velocity_cost": body_angular_velocity_cost,
            "posture_cost": posture_cost,
            "flight_indicator": flight_indicator,
            "geometric_flight_indicator": geometric_flight_indicator,
            "geometric_contact_count": geometric_contact_count,
            "obstacle_contact_cost": obstacle_contact_cost,
        }

    def _reward_from_components(self, components: dict[str, jax.Array]) -> jax.Array:
        config = self.config.reward_config
        if config.reward_profile == SIMPLE_REWARD_PROFILE:
            # Simple profile: exactly four normalized terms, as an alternative to
            # the full reward below.
            return simple_reward_from_components(components)
        if config.reward_profile == CHALLENGE_REWARD_PROFILE:
            return challenge_reward_from_components(components, config)
        if config.reward_profile not in {
            FULL_REWARD_PROFILE,
        }:
            raise ValueError(f"unsupported reward profile {config.reward_profile!r}")
        return (
            config.linear_tracking_weight * components["linear_tracking_reward"]
            + config.forward_progress_weight * components["forward_progress_reward"]
            + config.yaw_tracking_weight * components["yaw_tracking_reward"]
            + config.yaw_progress_weight * components["yaw_progress_reward"]
            + config.upright_weight * components["upright_reward"]
            + config.height_weight * components["height_reward"]
            + config.air_time_weight * components["air_time_reward"]
            + config.foot_clearance_weight * components["foot_clearance_reward"]
            + config.alive_weight * components["upright_reward"]
            - config.torque_penalty_weight * components["torque_cost"]
            - config.action_rate_penalty_weight * components["action_rate_cost"]
            - config.joint_velocity_penalty_weight * components["joint_velocity_cost"]
            - config.vertical_velocity_penalty_weight
            * components["vertical_velocity_cost"]
            - config.yaw_rate_penalty_weight * components["yaw_rate_cost"]
            - config.foot_slip_penalty_weight * components["foot_slip_speed"]
            - config.actuator_saturation_penalty_weight
            * components["actuator_saturation_fraction"]
            + config.support_quality_weight
            * components["support_quality_reward"]
            - config.synchronized_contact_penalty_weight
            * (
                components["synchronized_contact_transition_cost"]
                + components["flight_indicator"]
            )
            - config.body_angular_velocity_penalty_weight
            * components["body_angular_velocity_cost"]
            - config.posture_penalty_weight * components["posture_cost"]
            - config.obstacle_contact_penalty_weight
            * components["obstacle_contact_cost"]
        # Zero for every non-gait task, because `_gait_components` gates it.
            + self.config.gait_match_weight * components["gait_match_reward"]
        )

    def _metrics_dict(self, value: jax.Array) -> dict[str, jax.Array]:
        return {key: value for key in ROLLOUT_METRIC_KEYS}
