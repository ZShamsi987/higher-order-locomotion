"""Terrain geometry helpers shared by MuJoCo and MJX velocity tasks.

Covers the tilted slope plane, the procedural heightfield profiles (sand proxy,
rocks, hills, steps), terrain-conforming obstacle placement, and the per-episode
mixed-terrain bank used by the C5 tier. Every realized terrain carries a
content-addressed provenance payload.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np


TERRAIN_HEIGHT_CONTRACT = "slope-plane-clearance-v1"
PROCEDURAL_TERRAIN_CONTRACT = "procedural-heightfield-terrain-v2"
MJX_HEIGHTFIELD_SPHERE_MARGIN_M = 0.0

# --- C5 per-episode mixed-terrain bank ---------------------------------------
#
# ``mixed`` is the sixth C5 source arm: instead of one compiled terrain it draws
# a fresh realization from a fixed bank at every episode reset.  MJX makes
# ``geom_type``, ``hfield_size``, ``hfield_nrow/ncol`` and ``geom_sameframe``
# static (compile-time) while ``hfield_data``, ``geom_pos``, ``geom_size``,
# ``geom_friction`` and ``geom_solref`` stay traceable, so a bank is only
# expressible when every member compiles to the same structure and differs
# only in traceable arrays.  Two consequences follow:
#
# 1. ``flat`` natively compiles to a ``mjGEOM_PLANE`` floor with an empty
#    heightfield and a 1x1 low-bar strip, so it cannot share a jitted step with
#    the four heightfield profiles.  ``uniform_heightfield`` re-expresses it as a
#    zero-relief heightfield.  A plane and a zero-relief heightfield are not
#    numerically identical, so every C5 arm (including single-terrain ``flat``)
#    must use the uniform representation, or the mixed arm would be measured
#    against a different floor than the specialized arms.
# 2. All members share one elevation scale so ``hfield_size`` stays static.  The
#    scale is a power of two, which makes the divide-and-remultiply round trip
#    exact in float32 (a non-power-of-two scale such as the 0.18 m maximum
#    relief drifts by one ULP and that error is amplified by contact dynamics).
TERRAIN_BANK_CONTRACT = "procedural-terrain-bank-v1"
TERRAIN_BANK_ELEVATION_SCALE_M = 0.25
MIXED_TERRAIN_PROFILE = "mixed"
MIXED_TERRAIN_MEMBER_PROFILES = ("flat", "sand", "rocks", "hills", "steps")
# MuJoCo's "geom shares its body's rotation but not its position" encoding, which
# every non-flat heightfield profile compiles to.
_HEIGHTFIELD_FLOOR_SAMEFRAME = 3
# The traceable MJX model arrays a bank entry is allowed to vary.  Anything a
# member needs beyond this set is a structural difference and must fail closed.
TERRAIN_BANK_SWAPPED_FIELDS = (
    "geom_friction",
    "geom_pos",
    "geom_size",
    "geom_solref",
    "hfield_data",
)


@dataclass(frozen=True)
class TerrainProfileSpec:
    """Immutable definition of one procedural terrain treatment.

    ``sand`` is a proxy: MuJoCo/MJX does not model granular flow, so the
    treatment combines shallow ripples, reduced tangential traction, and a
    softer contact time constant.  It should not be described as validated
    granular sand.
    """

    name: str
    display_name: str
    description: str
    uses_heightfield: bool
    horizontal_radius_x_m: float
    horizontal_radius_y_m: float
    maximum_relief_m: float
    friction_multiplier: float
    contact_time_constant_s: float | None
    contact_damping_ratio: float | None
    rgba: tuple[float, float, float, float]


TERRAIN_PROFILES: dict[str, TerrainProfileSpec] = {
    "flat": TerrainProfileSpec(
        name="flat",
        display_name="Flat control",
        description="Nominal rigid plane used as the matched control.",
        uses_heightfield=False,
        horizontal_radius_x_m=8.0,
        horizontal_radius_y_m=3.0,
        maximum_relief_m=0.0,
        friction_multiplier=1.0,
        contact_time_constant_s=None,
        contact_damping_ratio=None,
        rgba=(0.30, 0.42, 0.31, 1.0),
    ),
    "sand": TerrainProfileSpec(
        name="sand",
        display_name="Sand proxy",
        description=(
            "Rigid shallow-ripple heightfield with reduced traction and softer "
            "contact; a disclosed proxy, not granular-media simulation."
        ),
        uses_heightfield=True,
        horizontal_radius_x_m=8.0,
        horizontal_radius_y_m=3.0,
        maximum_relief_m=0.045,
        friction_multiplier=0.58,
        contact_time_constant_s=0.035,
        contact_damping_ratio=1.25,
        rgba=(0.76, 0.61, 0.32, 1.0),
    ),
    "rocks": TerrainProfileSpec(
        name="rocks",
        display_name="Uneven rocks",
        description="Irregular multi-scale rigid rock field with localized ledges.",
        uses_heightfield=True,
        horizontal_radius_x_m=8.0,
        horizontal_radius_y_m=3.0,
        maximum_relief_m=0.13,
        friction_multiplier=0.92,
        contact_time_constant_s=0.020,
        contact_damping_ratio=1.0,
        rgba=(0.34, 0.37, 0.42, 1.0),
    ),
    "hills": TerrainProfileSpec(
        name="hills",
        display_name="Rolling hills",
        description="Smooth, low-frequency rolling terrain with changing local grade.",
        uses_heightfield=True,
        horizontal_radius_x_m=8.0,
        horizontal_radius_y_m=3.0,
        maximum_relief_m=0.18,
        friction_multiplier=1.0,
        contact_time_constant_s=0.020,
        contact_damping_ratio=1.0,
        rgba=(0.27, 0.50, 0.29, 1.0),
    ),
    "steps": TerrainProfileSpec(
        name="steps",
        display_name="Irregular steps",
        description="Piecewise-flat ascending and descending step sequence.",
        uses_heightfield=True,
        horizontal_radius_x_m=8.0,
        horizontal_radius_y_m=3.0,
        maximum_relief_m=0.15,
        friction_multiplier=1.0,
        contact_time_constant_s=0.020,
        contact_damping_ratio=1.0,
        rgba=(0.43, 0.48, 0.56, 1.0),
    ),
}


@dataclass(frozen=True)
class AppliedTerrain:
    """Compiled terrain data and its content-addressed evidence payload."""

    profile: TerrainProfileSpec
    seed: int
    rows: int
    columns: int
    normalized_heights: np.ndarray
    center_height_m: float
    digest: str
    # ``None`` reproduces the per-profile normalization exactly, so terrain
    # digests computed without a bank are unchanged byte for byte.  The bank
    # sets one shared power-of-two scale across all members instead.
    elevation_scale_m: float | None = None
    uniform_heightfield: bool = False

    @property
    def effective_elevation_scale_m(self) -> float:
        """Metres represented by a normalized height of 1.0."""
        if self.elevation_scale_m is None:
            return self.profile.maximum_relief_m
        return self.elevation_scale_m

    def payload(self) -> dict[str, object]:
        values = asdict(self.profile)
        values.update(
            {
                "contract": PROCEDURAL_TERRAIN_CONTRACT,
                "seed": self.seed,
                "rows": self.rows,
                "columns": self.columns,
                "center_height_m": self.center_height_m,
                "heightfield_sha256": hashlib.sha256(
                    np.asarray(self.normalized_heights, dtype=np.float32).tobytes()
                ).hexdigest(),
                "mjx_heightfield_sphere_margin_m": (
                    MJX_HEIGHTFIELD_SPHERE_MARGIN_M
                    if self.profile.uses_heightfield
                    else None
                ),
                "terrain_sha256": self.digest,
            }
        )
        if self.uniform_heightfield:
            values.update(_uniform_representation_fields(self.effective_elevation_scale_m))
        return values


def _uniform_representation_fields(elevation_scale_m: float) -> dict[str, object]:
    """Extra provenance emitted only by the uniform-heightfield representation.

    Kept out of the per-profile payload so that terrain digests recorded in
    existing layouts and manifests stay byte-identical.
    """
    return {
        "terrain_bank_contract": TERRAIN_BANK_CONTRACT,
        "uniform_heightfield": True,
        "elevation_scale_m": float(elevation_scale_m),
    }


def terrain_profile(name: str) -> TerrainProfileSpec:
    try:
        return TERRAIN_PROFILES[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown terrain profile {name!r}; available={tuple(TERRAIN_PROFILES)}"
        ) from exc


def _smooth(values: np.ndarray, passes: int) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    for _ in range(passes):
        result = (
            4.0 * result
            + np.roll(result, 1, axis=0)
            + np.roll(result, -1, axis=0)
            + np.roll(result, 1, axis=1)
            + np.roll(result, -1, axis=1)
        ) / 8.0
    return result


def procedural_heightfield(
    profile_name: str,
    *,
    seed: int,
    rows: int = 65,
    columns: int = 129,
) -> np.ndarray:
    """Return deterministic normalized row-major height samples in ``[0, 1]``."""
    profile = terrain_profile(profile_name)
    if rows < 3 or columns < 3:
        raise ValueError("terrain heightfields require at least 3x3 samples")
    if not profile.uses_heightfield:
        return np.zeros((rows, columns), dtype=np.float32)

    rng = np.random.default_rng(int(seed))
    x = np.linspace(-1.0, 1.0, columns, dtype=np.float64)
    y = np.linspace(-1.0, 1.0, rows, dtype=np.float64)
    xx, yy = np.meshgrid(x, y)

    if profile_name == "sand":
        phase = rng.uniform(-math.pi, math.pi)
        values = (
            0.58 * np.sin(11.0 * xx + 2.5 * yy + phase)
            + 0.24 * np.sin(19.0 * xx - 4.0 * yy - 0.5 * phase)
            + 0.18 * _smooth(rng.normal(size=(rows, columns)), 5)
        )
    elif profile_name == "rocks":
        coarse = _smooth(rng.normal(size=(rows, columns)), 3)
        fine = _smooth(rng.normal(size=(rows, columns)), 1)
        values = 0.75 * coarse + 0.25 * fine
        # Quantization creates small stable ledges without adding separate
        # collision bodies that would make contact counts topology-dependent.
        values = np.round(values * 5.0) / 5.0
    elif profile_name == "hills":
        phase_x, phase_y = rng.uniform(-math.pi, math.pi, size=2)
        values = (
            0.62 * np.sin(1.7 * math.pi * xx + phase_x)
            + 0.28 * np.cos(1.3 * math.pi * yy + phase_y)
            + 0.10 * np.sin(math.pi * (xx + yy))
        )
    elif profile_name == "steps":
        offset = int(rng.integers(0, 3))
        step_index = np.floor((xx + 1.0) * 5.0 + offset).astype(int)
        values = ((step_index % 6) - 2.5) + 0.25 * np.floor((yy + 1.0) * 2.0)
    else:  # pragma: no cover - guarded by terrain_profile.
        raise ValueError(f"profile {profile_name!r} has no generator")

    minimum = float(np.min(values))
    span = float(np.max(values) - minimum)
    if span <= 1e-12:
        raise ValueError(f"terrain profile {profile_name!r} is degenerate")
    normalized = (values - minimum) / span
    return np.asarray(normalized, dtype=np.float32)


def applied_terrain(
    profile_name: str,
    *,
    seed: int,
    rows: int = 65,
    columns: int = 129,
    uniform_heightfield: bool = False,
    elevation_scale_m: float | None = None,
) -> AppliedTerrain:
    """Realize one terrain.

    With ``uniform_heightfield`` the profile is expressed as a heightfield even
    when it is nominally flat, and heights are normalized against one shared
    ``elevation_scale_m`` rather than the profile's own relief.  That is what
    lets every C5 arm, and every member of a mixed-terrain bank, compile to an
    identical MJX structure.  The per-profile path is unchanged, so existing
    terrain digests are preserved exactly.
    """
    profile = terrain_profile(profile_name)
    if uniform_heightfield:
        if elevation_scale_m is None:
            elevation_scale_m = TERRAIN_BANK_ELEVATION_SCALE_M
        if elevation_scale_m < profile.maximum_relief_m:
            raise ValueError(
                f"elevation_scale_m={elevation_scale_m} cannot represent profile "
                f"{profile_name!r} whose relief is {profile.maximum_relief_m} m"
            )
        if math.frexp(elevation_scale_m)[0] != 0.5:
            raise ValueError(
                "elevation_scale_m must be a power of two so that the shared-scale "
                f"round trip is exact in float32; got {elevation_scale_m}"
            )
        profile = replace(profile, uses_heightfield=True)
    heights = procedural_heightfield(
        profile_name, seed=seed, rows=rows, columns=columns
    )
    if uniform_heightfield:
        # Absolute metres first, then divide by a power of two: exact in float32.
        absolute = heights.astype(np.float32) * np.float32(
            terrain_profile(profile_name).maximum_relief_m
        )
        heights = (absolute / np.float32(elevation_scale_m)).astype(np.float32)
        center = float(absolute[rows // 2, columns // 2])
    else:
        center = float(heights[rows // 2, columns // 2] * profile.maximum_relief_m)
    unsigned = {
        **asdict(profile),
        "contract": PROCEDURAL_TERRAIN_CONTRACT,
        "seed": int(seed),
        "rows": rows,
        "columns": columns,
        "center_height_m": center,
        "heightfield_sha256": hashlib.sha256(heights.tobytes()).hexdigest(),
        "mjx_heightfield_sphere_margin_m": (
            MJX_HEIGHTFIELD_SPHERE_MARGIN_M if profile.uses_heightfield else None
        ),
    }
    if uniform_heightfield:
        unsigned.update(_uniform_representation_fields(elevation_scale_m))
    digest = hashlib.sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return AppliedTerrain(
        profile=profile,
        seed=int(seed),
        rows=rows,
        columns=columns,
        normalized_heights=heights,
        center_height_m=center,
        digest=digest,
        elevation_scale_m=elevation_scale_m,
        uniform_heightfield=bool(uniform_heightfield),
    )


def terrain_height_bounds_over_box(
    terrain: AppliedTerrain,
    center_xy: tuple[float, float],
    half_size_xy: tuple[float, float],
) -> tuple[float, float]:
    """Exact bilinear-height extrema over an axis-aligned footprint.

    A bilinear cell reaches its extrema on the rectangle boundary/vertices, so
    evaluating footprint bounds plus every enclosed hfield grid coordinate is
    sufficient.  This lets long walls and bars extend down to the lowest local
    support and up by their declared height above the highest local support,
    preventing under-wall gaps on non-flat C5 terrain.
    """
    if not terrain.profile.uses_heightfield:
        return 0.0, 0.0
    lower_x, upper_x = center_xy[0] - half_size_xy[0], center_xy[0] + half_size_xy[0]
    lower_y, upper_y = center_xy[1] - half_size_xy[1], center_xy[1] + half_size_xy[1]
    grid_x = np.linspace(
        -terrain.profile.horizontal_radius_x_m,
        terrain.profile.horizontal_radius_x_m,
        terrain.columns,
    )
    grid_y = np.linspace(
        -terrain.profile.horizontal_radius_y_m,
        terrain.profile.horizontal_radius_y_m,
        terrain.rows,
    )
    xs = np.concatenate((
        np.asarray([lower_x, upper_x]),
        grid_x[(grid_x > lower_x) & (grid_x < upper_x)],
    ))
    ys = np.concatenate((
        np.asarray([lower_y, upper_y]),
        grid_y[(grid_y > lower_y) & (grid_y < upper_y)],
    ))
    heights = [terrain_height_at_xy_numpy(terrain, x, y) for x in xs for y in ys]
    return float(min(heights)), float(max(heights))


def terrain_conforming_low_bar_segments(
    terrain: AppliedTerrain,
    center_xy: tuple[float, float],
    half_size_xy: tuple[float, float],
    height_m: float,
) -> tuple[tuple[tuple[float, float], tuple[float, float], float, float], ...]:
    """Return a bounded terrain-conforming representation of a low bar.

    A heightfield bar is represented by two longitudinal by sixteen lateral
    strips.  Every strip starts at the minimum support height under its own
    footprint and has exactly the declared bar height.  Terrain therefore
    fills any part buried on the high side, while the exposed height can never
    exceed the dose and no under-bar opening is introduced.  The fixed 32-geom
    ceiling bounds the geom count; recursive tessellation is unbounded on
    discontinuous step and rock profiles.
    """
    if height_m <= 0.0:
        raise ValueError("low-bar height must be positive")

    x_slices = 2 if terrain.profile.uses_heightfield else 1
    y_slices = 16 if terrain.profile.uses_heightfield else 1
    lower_x = center_xy[0] - half_size_xy[0]
    upper_x = center_xy[0] + half_size_xy[0]
    lower_y = center_xy[1] - half_size_xy[1]
    upper_y = center_xy[1] + half_size_xy[1]
    x_breaks = np.linspace(lower_x, upper_x, x_slices + 1)
    y_breaks = np.linspace(lower_y, upper_y, y_slices + 1)

    segments = []
    for x0, x1 in zip(x_breaks[:-1], x_breaks[1:]):
        for y0, y1 in zip(y_breaks[:-1], y_breaks[1:]):
            center = ((float(x0) + float(x1)) / 2.0, (float(y0) + float(y1)) / 2.0)
            half = ((float(x1) - float(x0)) / 2.0, (float(y1) - float(y0)) / 2.0)
            bottom, _support_top = terrain_height_bounds_over_box(terrain, center, half)
            segments.append((center, half, bottom, bottom + height_m))
    if len(segments) > 32:  # the construction above is fixed-size; this should not fire
        raise AssertionError("low-bar strip construction exceeded its fixed ceiling")
    return tuple(segments)


def compile_terrain_model(
    model_path: str | Path,
    *,
    profile_name: str,
    seed: int,
    obstacle_course=None,
    challenge_layout=None,
    uniform_heightfield: bool = False,
    elevation_scale_m: float | None = None,
) -> tuple[mujoco.MjModel, AppliedTerrain]:
    """Compile a robot MJCF with one deterministic procedural terrain."""
    terrain = applied_terrain(
        profile_name,
        seed=seed,
        uniform_heightfield=uniform_heightfield,
        elevation_scale_m=elevation_scale_m,
    )
    path = Path(model_path)
    if not terrain.profile.uses_heightfield and obstacle_course is None and challenge_layout is None:
        model = mujoco.MjModel.from_xml_path(str(path))
        _apply_course_appearance(model, terrain.profile)
        return model, terrain

    spec = mujoco.MjSpec.from_file(str(path))
    if obstacle_course is not None:
        from holo.sim.obstacle_course import add_heading_locked_corridor

        if terrain.profile.uses_heightfield:
            raise ValueError("anti-bypass corridor is defined only on the flat control surface")
        add_heading_locked_corridor(spec, obstacle_course)
    if challenge_layout is not None:
        from holo.course.layouts import course_boundary_boxes

        if challenge_layout.terrain_profile != profile_name:
            raise ValueError("challenge layout terrain does not match compiled terrain")
        course_geometries = (
            *challenge_layout.obstacles,
            *course_boundary_boxes(challenge_layout),
        )
        for index, obstacle in enumerate(course_geometries):
            if obstacle.height_m <= 0.0:
                continue
            color = {
                "boundary": (0.12, 0.43, 0.67, 1.0),
                "low_bar": (0.95, 0.62, 0.10, 1.0),
                "tall_bar": (0.84, 0.18, 0.14, 1.0),
                "tall_block": (0.84, 0.18, 0.14, 1.0),
                "aperture_gate": (0.55, 0.25, 0.72, 1.0),
            }.get(obstacle.kind, (0.84, 0.18, 0.14, 1.0))
            if terrain.profile.uses_heightfield and obstacle.kind == "low_bar":
                physical_segments = terrain_conforming_low_bar_segments(
                    terrain,
                    obstacle.center_xy,
                    obstacle.half_size_xy,
                    obstacle.height_m,
                )
            else:
                terrain_bottom, terrain_top = terrain_height_bounds_over_box(
                    terrain, obstacle.center_xy, obstacle.half_size_xy
                )
                physical_segments = ((
                    obstacle.center_xy,
                    obstacle.half_size_xy,
                    terrain_bottom,
                    terrain_top + obstacle.height_m,
                ),)
            for segment_index, (center, half, box_bottom, box_top) in enumerate(
                physical_segments
            ):
                spec.worldbody.add_geom(
                    name=(
                        f"challenge_{index}_{obstacle.kind}_{obstacle.name}"
                        f"_segment{segment_index}"
                    ),
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[center[0], center[1], (box_bottom + box_top) / 2.0],
                    size=[half[0], half[1], (box_top - box_bottom) / 2.0],
                    friction=[1.0, 0.005, 0.0001],
                    rgba=color,
                )
    floor = spec.geom("floor")
    if floor is None or floor.type != mujoco.mjtGeom.mjGEOM_PLANE:
        raise ValueError(f"{path} must expose a plane geom named 'floor'")
    if not terrain.profile.uses_heightfield:
        model = spec.compile()
        _apply_course_appearance(model, terrain.profile)
        return model, terrain
    hfield = spec.add_hfield(
        name="holo_procedural_terrain",
        nrow=terrain.rows,
        ncol=terrain.columns,
        size=[
            terrain.profile.horizontal_radius_x_m,
            terrain.profile.horizontal_radius_y_m,
            terrain.effective_elevation_scale_m,
            0.10,
        ],
        userdata=terrain.normalized_heights.reshape(-1),
    )
    floor.type = mujoco.mjtGeom.mjGEOM_HFIELD
    floor.hfieldname = hfield.name
    floor.pos = [float(floor.pos[0]), float(floor.pos[1]), -terrain.center_height_m]
    friction = np.asarray(floor.friction, dtype=np.float64).copy()
    friction[0] *= terrain.profile.friction_multiplier
    floor.friction = friction
    if terrain.profile.contact_time_constant_s is not None:
        floor.solref = [
            terrain.profile.contact_time_constant_s,
            terrain.profile.contact_damping_ratio or 1.0,
        ]
    model = spec.compile()
    # MJX rejects HFIELD/SPHERE pairs whenever either geom carries a nonzero
    # margin or gap. Go2's vendor foot spheres use a 1 mm margin, so make the
    # required zero-margin override explicit and content-address it above.
    sphere_ids = np.flatnonzero(
        model.geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE)
    )
    model.geom_margin[sphere_ids] = MJX_HEIGHTFIELD_SPHERE_MARGIN_M
    model.geom_gap[sphere_ids] = 0.0
    if uniform_heightfield:
        # ``geom_sameframe`` is static in MJX. A zero-relief ``flat`` floor sits
        # exactly on the body origin, so MuJoCo collapses it to sameframe=1 and
        # the compiled step then skips the geom frame transform, ignoring any
        # per-episode ``geom_pos`` swapped in later and producing wrong contacts.
        # Pin the floor to the value every non-flat profile already compiles to
        # so all bank members share one static frame convention.
        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        model.geom_sameframe[floor_id] = _HEIGHTFIELD_FLOOR_SAMEFRAME
    _apply_course_appearance(model, terrain.profile)
    return model, terrain


@dataclass(frozen=True)
class TerrainBankEntry:
    """One realized terrain in a mixed-terrain bank."""

    profile_name: str
    seed: int
    terrain: AppliedTerrain

    def payload(self) -> dict[str, object]:
        return {
            "profile": self.profile_name,
            "terrain_seed": self.seed,
            "terrain_sha256": self.terrain.digest,
            "heightfield_sha256": self.terrain.payload()["heightfield_sha256"],
            "center_height_m": self.terrain.center_height_m,
        }


@dataclass(frozen=True)
class TerrainBank:
    """A fixed set of terrains one policy may be reset onto, per episode.

    ``donor_model`` supplies the static structure; ``swapped`` holds the stacked
    traceable arrays, indexed by ``terrain_index``.  Membership, order, and every
    per-member digest are content-addressed by ``digest`` so a training run can
    bind the exact terrain sequence it experienced.
    """

    entries: tuple[TerrainBankEntry, ...]
    donor_model: mujoco.MjModel
    swapped: dict[str, np.ndarray]
    elevation_scale_m: float
    digest: str

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def profile_names(self) -> tuple[str, ...]:
        return tuple(entry.profile_name for entry in self.entries)

    def payload(self) -> dict[str, object]:
        return {
            "contract": TERRAIN_BANK_CONTRACT,
            "elevation_scale_m": self.elevation_scale_m,
            "member_count": len(self.entries),
            "swapped_fields": list(TERRAIN_BANK_SWAPPED_FIELDS),
            "members": [entry.payload() for entry in self.entries],
            "terrain_bank_sha256": self.digest,
        }


def compile_terrain_bank(
    model_path: str | Path,
    *,
    members: Sequence[tuple[str, int]],
    challenge_layouts: Mapping[tuple[str, int], object] | None = None,
    elevation_scale_m: float = TERRAIN_BANK_ELEVATION_SCALE_M,
) -> TerrainBank:
    """Compile every member and verify they differ only in traceable arrays.

    ``members`` is an ordered ``(profile_name, terrain_seed)`` sequence.  Every
    member is compiled through the uniform-heightfield representation, so a
    nominally flat member is a zero-relief heightfield and shares the donor's
    structure.  Any member that differs from the donor in a static MJX array
    is a structural mismatch that no runtime swap can express, so it raises
    instead of producing wrong physics.
    """
    from mujoco import mjx  # local: keeps the NumPy-only import path GPU-free

    if not members:
        raise ValueError("a terrain bank requires at least one member")
    unknown = sorted({name for name, _ in members} - set(TERRAIN_PROFILES))
    if unknown:
        raise ValueError(f"unknown terrain profiles in bank: {unknown}")
    if len(set(members)) != len(members):
        raise ValueError(f"terrain bank members must be unique; got {list(members)}")

    entries: list[TerrainBankEntry] = []
    models: list[mujoco.MjModel] = []
    for profile_name, seed in members:
        layout = (
            None
            if challenge_layouts is None
            else challenge_layouts[(profile_name, int(seed))]
        )
        model, terrain = compile_terrain_model(
            model_path,
            profile_name=profile_name,
            seed=int(seed),
            challenge_layout=layout,
            uniform_heightfield=True,
            elevation_scale_m=elevation_scale_m,
        )
        entries.append(TerrainBankEntry(profile_name, int(seed), terrain))
        models.append(model)

    donor, donor_mx = models[0], mjx.put_model(models[0])
    stacked: dict[str, list[np.ndarray]] = {f: [] for f in TERRAIN_BANK_SWAPPED_FIELDS}
    for (profile_name, seed), model in zip(members, models):
        member_mx = mjx.put_model(model)
        for field in sorted(set(dir(donor_mx)) | set(dir(member_mx))):
            if field.startswith("_") or field in TERRAIN_BANK_SWAPPED_FIELDS:
                continue
            left = getattr(donor_mx, field, None)
            right = getattr(member_mx, field, None)
            if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray):
                continue
            if left.shape != right.shape or not np.array_equal(left, right):
                raise ValueError(
                    f"terrain bank member {profile_name!r}/seed{seed} differs from the "
                    f"donor in static MJX field {field!r}; a runtime swap cannot "
                    "express this and the bank would run wrong physics"
                )
        for field in TERRAIN_BANK_SWAPPED_FIELDS:
            stacked[field].append(np.asarray(getattr(member_mx, field)))

    swapped = {
        field: np.stack(values) for field, values in stacked.items() if values[0].size
    }
    unsigned = {
        "contract": TERRAIN_BANK_CONTRACT,
        "elevation_scale_m": float(elevation_scale_m),
        "members": [entry.payload() for entry in entries],
        "swapped_fields": sorted(swapped),
    }
    digest = hashlib.sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return TerrainBank(
        entries=tuple(entries),
        donor_model=donor,
        swapped=swapped,
        elevation_scale_m=float(elevation_scale_m),
        digest=digest,
    )


def _apply_course_appearance(
    model: mujoco.MjModel,
    profile: TerrainProfileSpec,
) -> None:
    """Force an opaque, untextured terrain while retaining obstacle colors."""
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_id < 0:
        raise ValueError("compiled model has no geom named 'floor'")
    model.geom_matid[floor_id] = -1
    model.geom_rgba[floor_id] = np.asarray(profile.rgba, dtype=np.float32)
    model.geom_rgba[:, 3] = 1.0


def terrain_height_at_xy_numpy(
    terrain: AppliedTerrain,
    x_position: float,
    y_position: float,
) -> float:
    """Bilinearly interpolate the compiled heightfield in world coordinates."""
    if not terrain.profile.uses_heightfield:
        return 0.0
    u = np.clip(
        (float(x_position) / terrain.profile.horizontal_radius_x_m + 1.0) * 0.5,
        0.0,
        1.0,
    ) * (terrain.columns - 1)
    v = np.clip(
        (float(y_position) / terrain.profile.horizontal_radius_y_m + 1.0) * 0.5,
        0.0,
        1.0,
    ) * (terrain.rows - 1)
    left, lower = int(math.floor(u)), int(math.floor(v))
    right, upper = min(left + 1, terrain.columns - 1), min(lower + 1, terrain.rows - 1)
    du, dv = u - left, v - lower
    heights = terrain.normalized_heights
    normalized = (
        (1.0 - du) * (1.0 - dv) * heights[lower, left]
        + du * (1.0 - dv) * heights[lower, right]
        + (1.0 - du) * dv * heights[upper, left]
        + du * dv * heights[upper, right]
    )
    return float(
        normalized * terrain.effective_elevation_scale_m - terrain.center_height_m
    )


def slope_quaternion(slope_degrees: float) -> np.ndarray:
    """Return the MuJoCo [w, x, y, z] quaternion for the tilted floor plane."""
    angle = math.radians(float(slope_degrees))
    return np.asarray(
        [math.cos(0.5 * angle), 0.0, -math.sin(0.5 * angle), 0.0],
        dtype=np.float64,
    )


def slope_normal(slope_degrees: float) -> np.ndarray:
    """Unit upward normal of the tilted floor plane in world coordinates."""
    angle = math.radians(float(slope_degrees))
    return np.asarray([-math.sin(angle), 0.0, math.cos(angle)], dtype=np.float64)


def terrain_height_at(x_position: float, slope_degrees: float) -> float:
    """World-z height of the infinite slope plane at a given world-x position."""
    return float(math.tan(math.radians(float(slope_degrees))) * float(x_position))


def terrain_clearance(position: np.ndarray, slope_degrees: float) -> float:
    """Signed clearance along the terrain normal, not absolute world height."""
    return float(np.dot(slope_normal(slope_degrees), np.asarray(position, dtype=np.float64)))


def quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Multiply MuJoCo [w, x, y, z] quaternions."""
    lw, lx, ly, lz = np.asarray(left, dtype=np.float64)
    rw, rx, ry, rz = np.asarray(right, dtype=np.float64)
    product = np.asarray(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float64,
    )
    return product / np.linalg.norm(product)


def terrain_aligned_root_qpos(home_qpos: np.ndarray, slope_degrees: float) -> np.ndarray:
    """Align a floating-base keyframe to the tilted support plane.

    The flat keyframe's root-z is treated as the desired terrain-normal
    clearance.  Root x/y are preserved, and root z is adjusted so the trunk starts
    at that same clearance over the tilted plane.
    """
    qpos = np.asarray(home_qpos, dtype=np.float64).copy()
    if qpos.shape[0] < 7:
        raise ValueError("floating-base qpos must contain root position and quaternion")
    normal = slope_normal(slope_degrees)
    target_clearance = float(home_qpos[2])
    qpos[2] = (target_clearance - normal[0] * qpos[0] - normal[1] * qpos[1]) / normal[2]
    qpos[3:7] = quat_multiply(slope_quaternion(slope_degrees), qpos[3:7])
    return qpos
