"""Canonical 12-joint mappings for the simulated robots.

Policies always see the Unitree-style canonical order
``FL, FR, RL, RR`` x ``HAA, HFE, KFE``. This module contains the only
robot-specific names and sign conventions needed to map that interface onto
the MuJoCo Menagerie Go1, Go2, ANYmal-C, and A1 models.
"""

# All policies use one canonical joint graph even when simulator names and axis
# signs differ, which allows controlled cross-morphology tests. Changing a mapping
# changes what a trained policy's actions mean, so rerun the parity, nominal
# rollout, and transfer checks afterward.

from __future__ import annotations

from dataclasses import dataclass

from holo.paths import require_robot_model_path
from holo.policies.joint_type_policy import JOINT_NAMES


@dataclass(frozen=True)
class SimulationRobotSpec:
    name: str
    model_joint_names: tuple[str, ...]
    actuator_names: tuple[str, ...]
    trunk_body_name: str
    keyframe_name: str
    camera_name: str | None
    foot_geom_names: tuple[str, ...] | None
    foot_body_names: tuple[str, ...] | None
    canonical_signs: tuple[float, ...]
    fall_height_fraction: float
    # Canonical HAA/HFE/KFE torque limits, repeated once per leg. These are the
    # declared hardware limits and may differ from the MuJoCo asset's default
    # actuator range.
    torque_limit_nm: tuple[float, ...]
    velocity_limit_rad_s: float

    @property
    def model_path(self):
        return require_robot_model_path(self.name)

    def validate(self) -> None:
        expected = len(JOINT_NAMES)
        for label, values in (
            ("model_joint_names", self.model_joint_names),
            ("actuator_names", self.actuator_names),
            ("canonical_signs", self.canonical_signs),
            ("torque_limit_nm", self.torque_limit_nm),
        ):
            if len(values) != expected:
                raise ValueError(f"{self.name} {label} must have {expected} entries")
        if any(limit <= 0.0 for limit in self.torque_limit_nm):
            raise ValueError(f"{self.name} torque limits must be positive")
        if (self.foot_geom_names is None) == (self.foot_body_names is None):
            raise ValueError(
                f"{self.name} must define exactly one foot lookup strategy"
            )


def _unitree_joint_names() -> tuple[str, ...]:
    return JOINT_NAMES


def _unitree_actuator_names() -> tuple[str, ...]:
    return tuple(name.removesuffix("_joint") for name in JOINT_NAMES)


def _a1_actuator_names() -> tuple[str, ...]:
    return tuple(
        name.replace("_joint", "").replace("_hip", "_hip").replace("_thigh", "_thigh").replace("_calf", "_calf")
        for name in JOINT_NAMES
    )


def _anymal_joint_names() -> tuple[str, ...]:
    legs = ("LF", "RF", "LH", "RH")
    parts = ("HAA", "HFE", "KFE")
    return tuple(f"{leg}_{part}" for leg in legs for part in parts)


def _per_leg_torque_limits(
    abduction_nm: float, hip_nm: float, knee_nm: float
) -> tuple[float, ...]:
    return (abduction_nm, hip_nm, knee_nm) * 4


SIMULATION_ROBOTS: dict[str, SimulationRobotSpec] = {
    "go1": SimulationRobotSpec(
        name="go1",
        model_joint_names=_unitree_joint_names(),
        actuator_names=_unitree_actuator_names(),
        trunk_body_name="trunk",
        keyframe_name="home",
        camera_name="tracking",
        foot_geom_names=("FL", "FR", "RL", "RR"),
        foot_body_names=None,
        canonical_signs=(1.0,) * 12,
        fall_height_fraction=0.67,
        torque_limit_nm=_per_leg_torque_limits(23.7, 23.7, 35.55),
        velocity_limit_rad_s=30.0,
    ),
    "go2": SimulationRobotSpec(
        name="go2",
        model_joint_names=_unitree_joint_names(),
        actuator_names=_unitree_actuator_names(),
        trunk_body_name="base",
        keyframe_name="home",
        camera_name="track",
        foot_geom_names=("FL", "FR", "RL", "RR"),
        foot_body_names=None,
        canonical_signs=(1.0,) * 12,
        fall_height_fraction=0.67,
        torque_limit_nm=_per_leg_torque_limits(23.7, 45.43, 45.43),
        velocity_limit_rad_s=30.0,
    ),
    "anymal_c": SimulationRobotSpec(
        name="anymal_c",
        model_joint_names=_anymal_joint_names(),
        actuator_names=_anymal_joint_names(),
        trunk_body_name="base",
        keyframe_name="standing",
        camera_name="track",
        foot_geom_names=None,
        foot_body_names=("LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK"),
        # FK characterization (see tests/test_anymal_canonical_signs.py): the
        # identity sign convention aligns HAA/HFE on every leg and the front
        # KFE joints with Go2. Hind KFE joints 8 and 11 cannot be aligned by a
        # sign flip: ANYmal-C's hind-knee configuration gives a different
        # trunk-frame foot-motion direction. Identity is kept as the canonical
        # convention and that pair is treated as a transfer covariate.
        canonical_signs=(1.0,) * 12,
        fall_height_fraction=0.62,
        torque_limit_nm=_per_leg_torque_limits(80.0, 80.0, 80.0),
        velocity_limit_rad_s=12.0,
    ),
    "a1": SimulationRobotSpec(
        name="a1",
        model_joint_names=_unitree_joint_names(),
        actuator_names=_a1_actuator_names(),
        trunk_body_name="trunk",
        keyframe_name="home",
        camera_name=None,
        foot_geom_names=None,
        foot_body_names=("FL_calf", "FR_calf", "RL_calf", "RR_calf"),
        canonical_signs=(1.0,) * 12,
        fall_height_fraction=0.67,
        torque_limit_nm=_per_leg_torque_limits(33.5, 33.5, 33.5),
        velocity_limit_rad_s=21.0,
    ),
}


def get_simulation_robot(name: str) -> SimulationRobotSpec:
    try:
        spec = SIMULATION_ROBOTS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown simulation robot {name!r}; available: {tuple(SIMULATION_ROBOTS)}"
        ) from exc
    spec.validate()
    return spec
