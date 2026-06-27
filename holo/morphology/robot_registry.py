# Morphology-level robot descriptions, kept separate from simulator names so the
# same cell-complex topology applies across Go2, A1, and ANYmal-class robots.
from __future__ import annotations

from dataclasses import dataclass

from holo.morphology.cell_complex import FOOT_NAMES, make_homology_aware_foot_complex
from holo.morphology.homology import BettiNumbers, betti_numbers
from holo.policies.joint_type_policy import JOINT_NAMES, JOINT_TYPES


@dataclass(frozen=True)
class RobotDescription:
    name: str
    family: str
    foot_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    joint_types: tuple[str, ...]
    nominal_hip_height_m: float
    nominal_mass_kg: float
    navigation_body_radius_m: float

    def open_gait_betti_numbers(self) -> BettiNumbers:
        return betti_numbers(make_homology_aware_foot_complex())


ROBOTS: dict[str, RobotDescription] = {
    "go2": RobotDescription(
        name="go2",
        family="unitree",
        foot_names=FOOT_NAMES,
        joint_names=JOINT_NAMES,
        joint_types=JOINT_TYPES,
        nominal_hip_height_m=0.32,
        nominal_mass_kg=15.0,
        navigation_body_radius_m=0.24,
    ),
    "anymal_c": RobotDescription(
        name="anymal_c",
        family="anybotics",
        foot_names=FOOT_NAMES,
        joint_names=JOINT_NAMES,
        joint_types=JOINT_TYPES,
        nominal_hip_height_m=0.48,
        nominal_mass_kg=50.0,
        navigation_body_radius_m=0.34,
    ),
    "a1": RobotDescription(
        name="a1",
        family="unitree",
        foot_names=FOOT_NAMES,
        joint_names=JOINT_NAMES,
        joint_types=JOINT_TYPES,
        nominal_hip_height_m=0.27,
        nominal_mass_kg=12.0,
        navigation_body_radius_m=0.22,
    ),
}


def get_robot(name: str) -> RobotDescription:
    try:
        return ROBOTS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown robot {name!r}; available robots: {tuple(ROBOTS)}"
        ) from exc


def shared_quadruped_skeleton() -> tuple[str, ...]:
    """Return the combinatorial skeleton shared by registered quadrupeds."""
    return FOOT_NAMES
