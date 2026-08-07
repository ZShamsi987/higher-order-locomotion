"""Simulator-neutral exteroception and architecture routing for the obstacle course."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable

import numpy as np

from holo.course.contract import ExteroceptionSpec
from holo.policies.joint_type_policy import LEGS


OBSTACLE_KINDS = frozenset(
    {"low_bar", "tall_bar", "tall_block", "aperture_gate", "boundary"}
)

# Footprint of the optional height grid, in the trunk frame, in metres.  Shared
# with the executed JAX scan in ``holo.sim.mjx_velocity_env._exteroception``:
# both the reference and the rollout must sample the same cells or the observed
# grid is not the one the contract describes.
HEIGHT_GRID_NEAR_M = 0.25
HEIGHT_GRID_FAR_M = 1.25
HEIGHT_GRID_HALF_WIDTH_M = 0.35


def symmetry_exteroception_permutation(
    operation_name: str,
    *,
    height_grid_enabled: bool,
    spec: ExteroceptionSpec,
    wrong_group: bool = False,
) -> np.ndarray:
    """Return the ray/grid feature action for a physical body symmetry.

    A sagittal or transverse reflection reverses the handedness of the local
    command frame, so it reverses the ray fan and each height-grid row.  Their
    composition is a 180-degree rotation and preserves feature order.  This is
    the sensor counterpart of the signed proprioceptive group action.
    """
    spec.validate()
    allowed = (
        {"identity", "wrong_cycle_1", "wrong_cycle_2", "wrong_cycle_3"}
        if wrong_group
        else {"identity", "left_right", "fore_aft", "diagonal"}
    )
    if operation_name not in allowed:
        raise ValueError(f"unsupported symmetry operation {operation_name!r}")
    if bool(height_grid_enabled) != bool(spec.height_grid_enabled):
        raise ValueError("height-grid flag must match the frozen exteroception spec")
    # The challenge digest covers this sensor action, so it is looked up from the
    # contract rather than recomputed here; the two cannot disagree.
    from holo.course.contract import SymmetryActionSpec

    action = SymmetryActionSpec.for_exteroception(spec)
    binding = (
        action.wrong_group_exteroception_target_to_source
        if wrong_group
        else action.exteroception_target_to_source
    )
    return np.asarray(dict(binding)[operation_name], dtype=np.int32)


@dataclass(frozen=True)
class AxisAlignedBox:
    name: str
    center_xy: tuple[float, float]
    half_size_xy: tuple[float, float]
    height_m: float
    kind: str = "tall_block"

    def __post_init__(self) -> None:
        # Obstacles are hashed into ``ChallengeLayout.digest()``.  Coerce to
        # float (and to tuple, since a list round-trips from JSON) so the digest
        # depends on geometry alone and is stable across a serialise/reload
        # cycle.  See ``holo.course.layouts.Waypoint.__post_init__``.
        object.__setattr__(
            self, "center_xy", tuple(float(value) for value in self.center_xy)
        )
        object.__setattr__(
            self, "half_size_xy", tuple(float(value) for value in self.half_size_xy)
        )
        object.__setattr__(self, "height_m", float(self.height_m))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        x, y = self.center_xy
        hx, hy = self.half_size_xy
        return x - hx, x + hx, y - hy, y + hy

    def validate(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("an obstacle name must be a non-empty string")
        if self.kind not in OBSTACLE_KINDS:
            raise ValueError(f"unknown obstacle kind {self.kind!r}")
        values = np.asarray(
            (*self.center_xy, *self.half_size_xy, self.height_m), dtype=float
        )
        if values.shape != (5,) or not np.isfinite(values).all():
            raise ValueError("obstacle geometry must contain five finite scalars")
        if min(self.half_size_xy) <= 0.0:
            raise ValueError("obstacle half-sizes must be strictly positive")
        if self.height_m < 0.0:
            raise ValueError("obstacle height must be non-negative")


def ray_plane_height_m(support_height_m: float, spec: ExteroceptionSpec) -> float:
    """Absolute world height of the planar ray fan, in metres.

    ``spec.trunk_cast_height_m`` is measured above local support (the ground
    or terrain surface beneath the robot), not above the trunk.  A box is seen
    by the fan when its top reaches this plane.

    Both the NumPy reference and the JAX fan in
    ``holo.sim.mjx_velocity_env._exteroception`` call this function so they
    use the same plane.  Measuring from the trunk instead would raise the plane
    by a trunk height (0.24 m to 0.51 m on a Go2) and hide every C3
    ``tall_bar`` and ``tall_block`` obstacle from the fan.

    Args:
        support_height_m: world z of the ground under the ray origin. Zero on
            the flat C1-C4 courses; the terrain surface height on C5 profiles.
            A Python float or any array or tracer.  The support term is not
            coerced, so this stays callable from inside a ``jax.jit`` trace.
        spec: the exteroception contract.

    Returns:
        World-frame z of the ray plane, in metres. A Python float when
        ``support_height_m`` is one, otherwise an array of the same type.
    """
    return support_height_m + float(spec.trunk_cast_height_m)


def _ray_box_distance(
    origin_xy: np.ndarray,
    direction_xy: np.ndarray,
    box: AxisAlignedBox,
) -> float | None:
    """Return the first non-negative 2-D slab intersection distance."""
    box.validate()
    origin_xy = np.asarray(origin_xy, dtype=float)
    direction_xy = np.asarray(direction_xy, dtype=float)
    if origin_xy.shape != (2,) or direction_xy.shape != (2,):
        raise ValueError("ray origins and directions must be 2-D")
    if not np.isfinite(np.concatenate((origin_xy, direction_xy))).all():
        return None
    if float(np.linalg.norm(direction_xy)) <= 1e-12:
        raise ValueError("a ray direction cannot be zero")
    lower_x, upper_x, lower_y, upper_y = box.bounds
    lower = np.asarray([lower_x, lower_y], dtype=float)
    upper = np.asarray([upper_x, upper_y], dtype=float)
    near = -np.inf
    far = np.inf
    for axis in range(2):
        if abs(float(direction_xy[axis])) < 1e-12:
            if not lower[axis] <= origin_xy[axis] <= upper[axis]:
                return None
            continue
        first = (lower[axis] - origin_xy[axis]) / direction_xy[axis]
        second = (upper[axis] - origin_xy[axis]) / direction_xy[axis]
        near = max(near, min(first, second))
        far = min(far, max(first, second))
    if far < max(near, 0.0):
        return None
    return float(max(near, 0.0))


def planar_ray_fan(
    *,
    trunk_xy: tuple[float, float],
    commanded_heading_rad: float,
    obstacles: Iterable[AxisAlignedBox],
    spec: ExteroceptionSpec,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Cast the 11-ray fan and return normalized ranges in [0, 1]."""
    spec.validate()
    origin = np.asarray(trunk_xy, dtype=float)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("the ray origin must contain two finite coordinates")
    if not math.isfinite(float(commanded_heading_rad)):
        raise ValueError("the commanded heading must be finite")
    all_boxes = tuple(obstacles)
    for box in all_boxes:
        box.validate()
    # The ray plane sits ``trunk_cast_height_m`` above local support.  Box
    # heights are also measured from support, so compare in that frame with
    # ``support_height_m=0.0``.
    plane = ray_plane_height_m(0.0, spec)
    boxes = tuple(box for box in all_boxes if box.height_m >= plane)
    ranges = np.full(spec.ray_count, spec.maximum_range_m, dtype=float)
    for index, offset in enumerate(spec.planar_angles_rad):
        angle = commanded_heading_rad + float(offset)
        direction = np.asarray([math.cos(angle), math.sin(angle)], dtype=float)
        hits = [
            distance
            for box in boxes
            if (distance := _ray_box_distance(origin, direction, box)) is not None
        ]
        if hits:
            ranges[index] = min(spec.maximum_range_m, min(hits))
    if rng is not None:
        ranges += rng.normal(0.0, spec.range_noise_std_m, size=ranges.shape)
        dropped = rng.random(ranges.shape) < spec.dropout_probability
        ranges[dropped] = spec.maximum_range_m
    return np.clip(ranges / spec.maximum_range_m, 0.0, 1.0).astype(np.float32)


def terrain_ray_distance(
    *,
    trunk_xy: tuple[float, float],
    direction_xy: tuple[float, float],
    support_height_m: float,
    terrain_height: Callable[[float, float], float],
    spec: ExteroceptionSpec,
) -> float:
    """First horizontal-ray intersection with a terrain surface.

    The planar sensor also sees terrain: a ridge or step that rises through
    the cast plane occludes the ray.  Sampling density is part of the
    contract, and this NumPy reference mirrors the JAX scan.
    """
    spec.validate()
    origin = np.asarray(trunk_xy, dtype=float)
    direction = np.asarray(direction_xy, dtype=float)
    if origin.shape != (2,) or direction.shape != (2,):
        raise ValueError("terrain ray origin and direction must be two-dimensional")
    if not np.isfinite(np.concatenate((origin, direction, [support_height_m]))).all():
        raise ValueError("terrain ray inputs must be finite")
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        raise ValueError("terrain ray direction cannot be zero")
    direction /= norm
    distances = np.linspace(
        spec.maximum_range_m / spec.terrain_ray_samples,
        spec.maximum_range_m,
        spec.terrain_ray_samples,
    )
    heights = np.asarray(
        [terrain_height(*(origin + distance * direction)) for distance in distances],
        dtype=float,
    )
    if not np.isfinite(heights).all():
        raise ValueError("terrain height callback returned a non-finite value")
    hits = np.flatnonzero(heights >= ray_plane_height_m(support_height_m, spec))
    return float(distances[hits[0]]) if hits.size else float(spec.maximum_range_m)


def height_scan(
    *,
    trunk_xyz: tuple[float, float, float],
    commanded_heading_rad: float,
    terrain_height: Callable[[float, float], float],
    spec: ExteroceptionSpec,
) -> np.ndarray:
    """Return the optional 5x3 forward elevation grid, trunk relative."""
    spec.validate()
    if not spec.height_grid_enabled:
        return np.empty((0,), dtype=np.float32)
    x0, y0, z0 = trunk_xyz
    if not np.isfinite(np.asarray((x0, y0, z0, commanded_heading_rad))).all():
        raise ValueError("height-scan pose and heading must be finite")
    forward = np.linspace(HEIGHT_GRID_NEAR_M, HEIGHT_GRID_FAR_M, spec.height_grid_rows)
    lateral = np.linspace(
        -HEIGHT_GRID_HALF_WIDTH_M, HEIGHT_GRID_HALF_WIDTH_M, spec.height_grid_columns
    )
    cosine, sine = math.cos(commanded_heading_rad), math.sin(commanded_heading_rad)
    values: list[float] = []
    for along in forward:
        for across in lateral:
            x = x0 + cosine * along - sine * across
            y = y0 + sine * along + cosine * across
            value = float(terrain_height(x, y) - z0)
            if not math.isfinite(value):
                raise ValueError("terrain height callback returned a non-finite value")
            values.append(value)
    return np.asarray(values, dtype=np.float32)


def route_exteroception(
    planar_ranges: np.ndarray,
    *,
    architecture: str,
) -> dict[str, np.ndarray]:
    """Route identical information content to architecture-natural locations.

    Consumers use only the entry appropriate to their architecture.  The full
    eleven-ray vector remains recoverable in every representation.
    """
    rays = np.asarray(planar_ranges, dtype=np.float32)
    if rays.shape != (11,):
        raise ValueError("the frozen exteroception contract requires exactly 11 planar rays")
    if not np.isfinite(rays).all() or np.any((rays < 0.0) | (rays > 1.0)):
        raise ValueError("normalized planar rays must be finite values in [0, 1]")
    if architecture in {"monolithic_mlp", "joint_mlp"}:
        return {"joint_features": np.tile(rays, (12, 1))}
    if architecture in {"attention", "body_transformer"}:
        return {"exteroception_tokens": rays[:, None]}
    if architecture == "gnn":
        return {"trunk_features": rays.copy()}
    if architecture in {"hodge", "eq_hodge", "rhmp_diag", "rhmp_rank8"}:
        # Four angular sectors own the directionally closest ray samples.  Both
        # foot 0-cells and limb 2-cells receive the same sector values.
        sectors = np.array_split(np.arange(11), len(LEGS))
        width = max(len(indices) for indices in sectors)
        routed = np.ones((len(LEGS), width), dtype=np.float32)
        mask = np.zeros_like(routed)
        for leg_index, indices in enumerate(sectors):
            routed[leg_index, : len(indices)] = rays[indices]
            mask[leg_index, : len(indices)] = 1.0
        return {
            "foot_0_cells": routed.copy(),
            "limb_2_cells": routed.copy(),
            "sector_mask": mask,
            "ray_order": np.concatenate(sectors).astype(np.int64),
        }
    raise ValueError(f"unsupported architecture for exteroception routing: {architecture}")


__all__ = [
    "AxisAlignedBox",
    "HEIGHT_GRID_FAR_M",
    "HEIGHT_GRID_HALF_WIDTH_M",
    "HEIGHT_GRID_NEAR_M",
    "OBSTACLE_KINDS",
    "height_scan",
    "planar_ray_fan",
    "ray_plane_height_m",
    "route_exteroception",
    "symmetry_exteroception_permutation",
    "terrain_ray_distance",
]
