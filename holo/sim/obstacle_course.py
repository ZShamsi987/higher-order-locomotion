"""Heading-locked corridor contract for the anti-bypass obstacle experiment."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import mujoco


OBSTACLE_COURSE_CONTRACT = "heading-locked-corridor-v1"


@dataclass(frozen=True)
class HeadingLockedCorridorSpec:
    """One corridor/obstacle geometry for the anti-bypass corridor evaluation.

    The walls prevent diagonal bypass. Small reset lateral/yaw perturbations are
    evaluation noise, while obstacle height is the only dose variable.
    """

    obstacle_height_m: float
    obstacle_x_m: float = 1.25
    obstacle_half_depth_m: float = 0.12
    # 0.55 m clears Go2/ANYmal-C lateral foot swing in nominal locomotion. The
    # obstacle still spans the full inner width, so widening cannot create a
    # diagonal bypass route.
    corridor_half_width_m: float = 0.55
    corridor_start_x_m: float = -0.75
    corridor_end_x_m: float = 3.25
    wall_half_thickness_m: float = 0.04
    wall_height_m: float = 0.55
    success_margin_m: float = 0.45
    reset_lateral_jitter_m: float = 0.02
    reset_yaw_jitter_rad: float = 0.04

    def validate(self) -> None:
        if not 0.0 <= self.obstacle_height_m <= 0.40:
            raise ValueError("obstacle height must lie in [0, 0.40] m")
        if self.corridor_half_width_m <= 0.25:
            raise ValueError("corridor is too narrow for a quadruped body")
        if not self.corridor_start_x_m < self.obstacle_x_m < self.corridor_end_x_m:
            raise ValueError("obstacle must lie inside the corridor")

    def payload(self) -> dict[str, object]:
        self.validate()
        return {"contract": OBSTACLE_COURSE_CONTRACT, **asdict(self)}

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.payload(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def add_heading_locked_corridor(spec: mujoco.MjSpec, course: HeadingLockedCorridorSpec) -> None:
    """Add named static boxes so contacts can be classified unambiguously."""
    course.validate()
    length = course.corridor_end_x_m - course.corridor_start_x_m
    center_x = 0.5 * (course.corridor_start_x_m + course.corridor_end_x_m)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        spec.worldbody.add_geom(
            name=f"holo_corridor_wall_{side}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[center_x, sign * (course.corridor_half_width_m + course.wall_half_thickness_m), course.wall_height_m / 2.0],
            size=[length / 2.0, course.wall_half_thickness_m, course.wall_height_m / 2.0],
            friction=[1.0, 0.005, 0.0001], rgba=[0.25, 0.32, 0.45, 1.0],
        )
    if course.obstacle_height_m > 0.0:
        spec.worldbody.add_geom(
            name="holo_obstacle_bar", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[course.obstacle_x_m, 0.0, course.obstacle_height_m / 2.0],
            size=[course.obstacle_half_depth_m, course.corridor_half_width_m, course.obstacle_height_m / 2.0],
            friction=[1.0, 0.005, 0.0001], rgba=[0.75, 0.28, 0.20, 1.0],
        )


__all__ = ["HeadingLockedCorridorSpec", "OBSTACLE_COURSE_CONTRACT", "add_heading_locked_corridor"]
