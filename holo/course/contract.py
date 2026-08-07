"""Versioned obstacle-course locomotion, sensing, and eligibility contract.

These pieces are versioned together. A single canonical payload and digest
prevents training under one command/reward contract and evaluating under another.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np


CHALLENGE_CONTRACT_VERSION = "holo-challenge-contract-v13-unconstrained-gait"
EXTEROCEPTION_CONTRACT_VERSION = "holo-exteroception-v2-terrain-rays"
SYMMETRY_ACTION_CONTRACT_VERSION = "holo-physical-symmetry-action-v1"
CHALLENGE_REWARD_PROFILE = "challenge_locomotion_v2"
ELIGIBILITY_DISTANCE_M = 1.70
ELIGIBILITY_REQUIRED_SUCCESSES = 8
ELIGIBILITY_TRIALS = 10


class CommandMode(str, Enum):
    # There is no REVERSE_ONLY member: CommandModeSpec validates one sampling
    # weight per mode, so adding a mode would change the contract digest. A
    # negative forward command is classified FORWARD_ONLY (the "no lateral, no
    # yaw" mode) and ``command_behavior_label`` distinguishes it in captions.
    # The sampler never emits a negative forward speed, so this is defensive.
    FORWARD_ONLY = "forward_only"
    TURN_IN_PLACE = "turn_in_place"
    ARC = "arc"
    BLENDED_TWIST = "blended_twist"


@dataclass(frozen=True)
class CommandModeSpec:
    weights: tuple[float, float, float, float] = (0.40, 0.20, 0.25, 0.15)
    forward_range_m_s: tuple[float, float] = (0.20, 0.80)
    lateral_max_m_s: float = 0.25
    yaw_rate_max_rad_s: float = 0.60
    turn_forward_speed_m_s: float = 0.0

    def validate(self) -> None:
        if len(self.weights) != len(CommandMode):
            raise ValueError("one command-mode weight is required per mode")
        if any(weight < 0.0 for weight in self.weights) or not math.isclose(
            sum(self.weights), 1.0, abs_tol=1e-9
        ):
            raise ValueError("command-mode weights must be non-negative and sum to one")
        low, high = self.forward_range_m_s
        if not 0.0 < low < high:
            raise ValueError("forward speed range must be positive and increasing")

    def sample(self, rng: np.random.Generator) -> tuple[CommandMode, np.ndarray]:
        """Sample a labelled command without mixing task semantics."""
        self.validate()
        modes = tuple(CommandMode)
        mode = modes[int(rng.choice(len(modes), p=self.weights))]
        low, high = self.forward_range_m_s
        forward = float(rng.uniform(low, high))
        lateral = float(rng.uniform(-self.lateral_max_m_s, self.lateral_max_m_s))
        yaw = float(rng.uniform(-self.yaw_rate_max_rad_s, self.yaw_rate_max_rad_s))
        if mode is CommandMode.FORWARD_ONLY:
            command = (forward, 0.0, 0.0)
        elif mode is CommandMode.TURN_IN_PLACE:
            command = (self.turn_forward_speed_m_s, 0.0, yaw)
        elif mode is CommandMode.ARC:
            command = (forward, 0.0, yaw)
        else:
            command = (forward, lateral, yaw)
        return mode, np.asarray(command, dtype=np.float32)


@dataclass(frozen=True)
class ChallengeRewardSpec:
    """Obstacle-course reward profile, added alongside the existing profiles."""

    profile: str = CHALLENGE_REWARD_PROFILE
    # Most reward weight sits on heading progress, the quantity the task
    # measures, rather than on the velocity-match proxy. Progress clips at the
    # commanded speed, so it plateaus, and pronking can reach that plateau as
    # cheaply as walking; the flight and vertical-velocity penalties are sized
    # against that. These values mirror CHALLENGE_REWARD_OVERRIDES in
    # holo/tasks/reward_profiles.py, which holds the executed weights.
    linear_tracking_weight: float = 1.0
    heading_progress_weight: float = 3.0
    signed_heading_tracking_weight: float = 2.0
    signed_heading_tracking_scale: float = 12.0
    signed_yaw_progress_weight: float = 1.5
    upright_weight: float = 0.25
    height_weight: float = 0.15
    air_time_weight: float = 0.50
    alive_weight: float = 0.0
    torque_penalty_weight: float = 0.00020
    action_rate_penalty_weight: float = 0.015
    joint_velocity_penalty_weight: float = 0.001
    vertical_velocity_penalty_weight: float = 0.20
    foot_slip_penalty_weight: float = 0.0
    actuator_saturation_penalty_weight: float = 0.15
    support_quality_weight: float = 0.0
    synchronized_contact_penalty_weight: float = 0.30
    body_angular_velocity_penalty_weight: float = 0.15
    posture_penalty_weight: float = 0.08
    obstacle_contact_penalty_weight: float = 1.0
    fall_penalty: float = 12.0

    def validate(self) -> None:
        if self.profile != CHALLENGE_REWARD_PROFILE:
            raise ValueError("challenge reward profile name is immutable")
        locomotion = self.heading_progress_weight + self.signed_heading_tracking_weight
        survival = self.upright_weight + self.height_weight + self.alive_weight
        if locomotion <= 5.0 * survival:
            raise ValueError("progress and heading terms must dominate survival-in-place")


@dataclass(frozen=True)
class MotionQualitySpec:
    """Fail-closed rollout criteria; clips never select or rescue a policy."""

    maximum_flight_fraction: float = 0.08
    maximum_synchronized_transition_fraction: float = 0.12
    maximum_mean_foot_slip_m_s: float = 0.20
    maximum_p95_tilt_rad: float = 0.35
    maximum_actuator_saturation_fraction: float = 0.10
    maximum_mean_tracking_error_m_s: float = 0.30
    maximum_obstacle_contact_fraction: float = 0.05

    def accepts(self, summary: Mapping[str, object]) -> bool:
        required = {
            "rollout_flight_fraction": self.maximum_flight_fraction,
            "rollout_synchronized_contact_transition_fraction": (
                self.maximum_synchronized_transition_fraction
            ),
            "rollout_mean_foot_slip_speed": self.maximum_mean_foot_slip_m_s,
            "rollout_p95_tilt_rad": self.maximum_p95_tilt_rad,
            "rollout_actuator_saturation_fraction": (
                self.maximum_actuator_saturation_fraction
            ),
            "rollout_mean_tracking_error": self.maximum_mean_tracking_error_m_s,
            "rollout_obstacle_contact_fraction": (
                self.maximum_obstacle_contact_fraction
            ),
        }
        # A missing key is a wiring error, not a rejected rollout. Returning
        # False would fail every rollout and floor a whole tier at zero while
        # looking like a real architecture result. Absent keys therefore raise;
        # only out-of-bounds or non-finite values return False.
        missing = sorted(name for name in required if name not in summary)
        if missing:
            raise KeyError(
                "motion-quality gate cannot score a rollout summary missing "
                f"{missing}; the rollout emitter and MotionQualitySpec have "
                "drifted apart"
            )
        try:
            return bool(
                not bool(summary.get("rollout_fell", True))
                and all(
                    math.isfinite(float(summary[name]))
                    and float(summary[name]) <= limit
                    for name, limit in required.items()
                )
            )
        except (TypeError, ValueError):
            return False


@dataclass(frozen=True)
class InitialPoseSpec:
    """Held-out reset perturbations used to estimate per-seed success probability."""

    longitudinal_jitter_m: float = 0.03
    lateral_jitter_m: float = 0.05
    yaw_jitter_rad: float = 0.05

    def validate(self) -> None:
        if min(
            self.longitudinal_jitter_m,
            self.lateral_jitter_m,
            self.yaw_jitter_rad,
        ) <= 0.0:
            raise ValueError("challenge reset jitter must be strictly positive")


@dataclass(frozen=True)
class TrainingCurriculumSpec:
    """Obstacle-course training schedule shared by every architecture."""

    schema: str = "holo-locomotion-curriculum-v1"
    warmup_fraction: float = 0.25
    warmup_task: str = "identical contract with challenge_layout removed"
    course_task: str = "frozen challenge layout"
    optimizer_state_reinitialized_between_phases: bool = True
    course_seed_offset: int = 100_000

    def validate(self) -> None:
        if self.schema != "holo-locomotion-curriculum-v1":
            raise ValueError("unsupported obstacle-course curriculum schema")
        if not 0.0 < self.warmup_fraction < 1.0:
            raise ValueError("curriculum warm-up fraction must lie in (0, 1)")
        if not self.optimizer_state_reinitialized_between_phases:
            raise ValueError(
                "the current Brax two-stage implementation reinitializes optimizer state; "
                "the frozen contract must disclose that behavior"
            )
        if self.course_seed_offset <= 0:
            raise ValueError("course phase must use a positive disjoint seed offset")


@dataclass(frozen=True)
class ExteroceptionSpec:
    version: str = EXTEROCEPTION_CONTRACT_VERSION
    ray_count: int = 11
    field_of_view_degrees: float = 120.0
    maximum_range_m: float = 3.0
    trunk_cast_height_m: float = 0.24
    terrain_ray_samples: int = 128
    height_grid_rows: int = 5
    height_grid_columns: int = 3
    height_grid_enabled: bool = False
    range_noise_std_m: float = 0.015
    dropout_probability: float = 0.05
    height_grid_noise_std_m: float = 0.015
    height_grid_dropout_probability: float = 0.05

    def validate(self) -> None:
        if self.version != EXTEROCEPTION_CONTRACT_VERSION:
            raise ValueError("unsupported exteroception contract")
        if self.ray_count != 11 or self.field_of_view_degrees != 120.0:
            raise ValueError("v1 freezes 11 planar rays over +/-60 degrees")
        if self.maximum_range_m != 3.0:
            raise ValueError("v1 freezes the planar ray range at 3.0 m")
        if self.terrain_ray_samples != 128:
            raise ValueError("v2 freezes 128 terrain samples per planar ray")
        if not 0.0 <= self.dropout_probability < 1.0:
            raise ValueError("dropout probability must lie in [0, 1)")
        if self.range_noise_std_m < 0.0:
            raise ValueError("range noise must be non-negative")
        if self.height_grid_noise_std_m != 0.015:
            raise ValueError("v2 freezes height-grid noise at 0.015 m")
        if self.height_grid_dropout_probability != 0.05:
            raise ValueError("v2 freezes height-grid dropout at 0.05")

    @property
    def planar_angles_rad(self) -> np.ndarray:
        self.validate()
        half = math.radians(self.field_of_view_degrees / 2.0)
        return np.linspace(-half, half, self.ray_count, dtype=np.float64)

    @property
    def observation_size(self) -> int:
        return self.ray_count + (
            self.height_grid_rows * self.height_grid_columns
            if self.height_grid_enabled
            else 0
        )


@dataclass(frozen=True)
class SymmetryActionSpec:
    """Complete physical and wrong-group actions for the symmetry ablation."""

    version: str = SYMMETRY_ACTION_CONTRACT_VERSION
    physical_leg_target_to_source: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("identity", (0, 1, 2, 3)),
        ("left_right", (1, 0, 3, 2)),
        ("fore_aft", (2, 3, 0, 1)),
        ("diagonal", (3, 2, 1, 0)),
    )
    wrong_group_leg_target_to_source: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("identity", (0, 1, 2, 3)),
        ("wrong_cycle_1", (2, 0, 3, 1)),
        ("wrong_cycle_2", (3, 2, 1, 0)),
        ("wrong_cycle_3", (1, 3, 0, 2)),
    )
    signed_shared_feature_indices: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("identity", ()),
        ("left_right", (4, 5, 7, 9, 11, 13, 16)),
        ("fore_aft", (3, 5, 6, 10, 11, 12, 15)),
        ("diagonal", (3, 4, 6, 7, 9, 10, 12, 13, 15, 16)),
    )
    flipped_joint_types: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("identity", ()),
        ("left_right", ("HAA",)),
        ("fore_aft", ("HFE", "KFE")),
        ("diagonal", ("HAA", "HFE", "KFE")),
    )
    exteroception_target_to_source: tuple[tuple[str, tuple[int, ...]], ...] = ()
    wrong_group_exteroception_target_to_source: tuple[
        tuple[str, tuple[int, ...]], ...
    ] = ()

    @staticmethod
    def for_exteroception(spec: ExteroceptionSpec) -> "SymmetryActionSpec":
        spec.validate()
        planar = tuple(range(spec.ray_count))
        planar_reversed = tuple(reversed(planar))
        if spec.height_grid_enabled:
            height = tuple(
                spec.ray_count + row * spec.height_grid_columns + column
                for row in range(spec.height_grid_rows)
                for column in range(spec.height_grid_columns)
            )
            height_reversed = tuple(
                spec.ray_count + row * spec.height_grid_columns + column
                for row in range(spec.height_grid_rows)
                for column in reversed(range(spec.height_grid_columns))
            )
        else:
            height = ()
            height_reversed = ()
        identity = planar + height
        reflected = planar_reversed + height_reversed
        return SymmetryActionSpec(
            exteroception_target_to_source=(
                ("identity", identity),
                ("left_right", reflected),
                ("fore_aft", reflected),
                ("diagonal", identity),
            ),
            # The wrong cyclic leg action still gets an exteroception
            # representation with the same 2-identity/2-reflection character
            # as the physical action. Otherwise wrong-group controls with rays
            # would leave every ray fixed and face a weaker constraint.
            wrong_group_exteroception_target_to_source=(
                ("identity", identity),
                ("wrong_cycle_1", reflected),
                ("wrong_cycle_2", identity),
                ("wrong_cycle_3", reflected),
            ),
        )

    def validate(self, exteroception: ExteroceptionSpec) -> None:
        if self.version != SYMMETRY_ACTION_CONTRACT_VERSION:
            raise ValueError("unsupported symmetry-action contract")
        expected = SymmetryActionSpec.for_exteroception(exteroception)
        if self != expected:
            raise ValueError("symmetry action differs from the frozen complete action")


@dataclass(frozen=True)
class EligibilitySpec:
    distance_m: float = ELIGIBILITY_DISTANCE_M
    required_successes: int = ELIGIBILITY_REQUIRED_SUCCESSES
    trials: int = ELIGIBILITY_TRIALS
    perturbed_reset: bool = True

    def passes(self, distances_m: Sequence[float], fell: Sequence[bool]) -> bool:
        distances = np.asarray(distances_m, dtype=float)
        falls = np.asarray(fell, dtype=bool)
        if distances.shape != (self.trials,) or falls.shape != (self.trials,):
            raise ValueError(f"eligibility requires exactly {self.trials} paired trials")
        successes = (distances >= self.distance_m) & ~falls
        return int(np.sum(successes)) >= self.required_successes


@dataclass(frozen=True)
class ChallengeContract:
    version: str = CHALLENGE_CONTRACT_VERSION
    commands: CommandModeSpec = CommandModeSpec()
    reward: ChallengeRewardSpec = ChallengeRewardSpec()
    exteroception: ExteroceptionSpec = ExteroceptionSpec()
    symmetry_action: SymmetryActionSpec = SymmetryActionSpec.for_exteroception(
        ExteroceptionSpec()
    )
    eligibility: EligibilitySpec = EligibilitySpec()
    motion_quality: MotionQualitySpec = MotionQualitySpec()
    initial_pose: InitialPoseSpec = InitialPoseSpec()
    training_curriculum: TrainingCurriculumSpec = TrainingCurriculumSpec()
    # A waypoint capture is not a turning success unless the trunk has also
    # achieved the incoming segment heading.  C1 applies the same bound across
    # the complete heading-locked approach; C2 applies it at capture.
    terminal_heading_tolerance_rad: float = math.radians(15.0)

    def payload(self) -> dict[str, object]:
        self.validate()
        return asdict(self)

    def digest(self) -> str:
        encoded = json.dumps(
            self.payload(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def validate(self) -> None:
        if self.version != CHALLENGE_CONTRACT_VERSION:
            raise ValueError("unsupported challenge contract version")
        self.commands.validate()
        self.reward.validate()
        self.exteroception.validate()
        self.symmetry_action.validate(self.exteroception)
        self.initial_pose.validate()
        self.training_curriculum.validate()
        if not math.isclose(
            self.terminal_heading_tolerance_rad,
            math.radians(15.0),
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise ValueError("terminal heading tolerance differs from the frozen 15 degrees")

    def binding(self) -> dict[str, object]:
        return {"contract": self.payload(), "contract_sha256": self.digest()}


def challenge_contract(*, height_scan: bool = False) -> ChallengeContract:
    exteroception = ExteroceptionSpec(height_grid_enabled=height_scan)
    return ChallengeContract(
        exteroception=exteroception,
        symmetry_action=SymmetryActionSpec.for_exteroception(exteroception),
    )


def command_mode_for(command: Sequence[float], *, tolerance: float = 1e-6) -> CommandMode:
    values = np.asarray(command, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("a command must contain finite vx, vy, and yaw-rate values")
    forward, lateral, yaw = values
    if abs(forward) <= tolerance and abs(lateral) <= tolerance and abs(yaw) > tolerance:
        return CommandMode.TURN_IN_PLACE
    if abs(lateral) <= tolerance and abs(yaw) <= tolerance:
        return CommandMode.FORWARD_ONLY
    if forward > tolerance and abs(lateral) <= tolerance and abs(yaw) > tolerance:
        return CommandMode.ARC
    return CommandMode.BLENDED_TWIST


def command_behavior_label(command: Sequence[float]) -> str:
    """Return an unambiguous human-facing motion label for video overlays."""
    mode = command_mode_for(command)
    forward, lateral, yaw = (float(value) for value in command)
    if mode is CommandMode.FORWARD_ONLY:
        # A negative forward speed classifies as FORWARD_ONLY (see CommandMode),
        # so the caption tests the sign itself to avoid labelling a robot that
        # walks backwards as "FORWARD WALK".
        if forward < 0.0:
            return "REVERSE WALK"
        if forward == 0.0:
            return "HOLD POSITION"
        return "FORWARD WALK"
    if mode is CommandMode.TURN_IN_PLACE:
        return "TURN LEFT IN PLACE" if yaw > 0.0 else "TURN RIGHT IN PLACE"
    if mode is CommandMode.ARC:
        return "LEFT ARC WALK" if yaw > 0.0 else "RIGHT ARC WALK"
    if abs(lateral) > abs(yaw):
        return "BLENDED LEFT STRAFE" if lateral > 0.0 else "BLENDED RIGHT STRAFE"
    return "BLENDED LEFT TURN" if yaw > 0.0 else "BLENDED RIGHT TURN"


def validate_contract_binding(summary: Mapping[str, object]) -> ChallengeContract:
    payload = summary.get("contract")
    digest = summary.get("contract_sha256")
    if not isinstance(payload, Mapping):
        raise ValueError("summary does not contain a challenge contract")
    expected = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    if digest != expected:
        raise ValueError("challenge contract digest mismatch")
    if payload.get("version") != CHALLENGE_CONTRACT_VERSION:
        raise ValueError("summary uses an unsupported challenge contract")
    contract = challenge_contract(
        height_scan=bool(payload.get("exteroception", {}).get("height_grid_enabled", False))
    )
    # JSON round-trips tuples as lists, so the canonical digest is the exact
    # representation-independent equality check.
    if digest != contract.digest():
        raise ValueError("summary challenge contract differs from the frozen current contract")
    return contract


__all__ = [
    "CHALLENGE_CONTRACT_VERSION",
    "CHALLENGE_REWARD_PROFILE",
    "ELIGIBILITY_DISTANCE_M",
    "ELIGIBILITY_REQUIRED_SUCCESSES",
    "ELIGIBILITY_TRIALS",
    "EXTEROCEPTION_CONTRACT_VERSION",
    "SYMMETRY_ACTION_CONTRACT_VERSION",
    "ChallengeContract",
    "ChallengeRewardSpec",
    "CommandMode",
    "CommandModeSpec",
    "EligibilitySpec",
    "InitialPoseSpec",
    "TrainingCurriculumSpec",
    "MotionQualitySpec",
    "ExteroceptionSpec",
    "SymmetryActionSpec",
    "challenge_contract",
    "command_mode_for",
    "command_behavior_label",
    "validate_contract_binding",
]
