"""Deterministic C1-C5 layouts and the geometric solvability guard."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import heapq
import json
import math
from typing import Iterable

import numpy as np

from holo.course.sensing import AxisAlignedBox


class ChallengeTier(str, Enum):
    C1 = "c1_waypoint"
    C2 = "c2_diagonal_waypoint"
    C3 = "c3_bypass_or_climb"
    C4 = "c4_gauntlet"
    C5 = "c5_cross_terrain_gauntlet"


TERRAIN_PROFILES = ("flat", "sand", "rocks", "hills", "steps")

# Obstacle kinds a walking quadruped is expected to step over rather than walk
# around. The route planner is a 2-D footprint search and cannot represent
# stepping, so without this set it would inflate a 0.08-0.14 m curb exactly like
# a 0.45 m block: it would route every "shortest feasible path" around a bar that
# is meant to be crossed, and would declare any course with a corridor-spanning
# curb unsolvable. Only kinds whose height is bounded below the step-over
# envelope may appear here: ``low_bar`` is capped at 0.14 m by ``c4_layout`` and
# at 0.16 m by ``c3_layout``. ``tall_bar``, ``tall_block``, ``aperture_gate`` and
# ``boundary`` are all meant to be unjumpable.
STEPPABLE_OBSTACLE_KINDS = frozenset({"low_bar"})

# Maximum height that may be declared steppable, so a future edit cannot widen
# the set into something the robot cannot actually cross.
MAXIMUM_STEPPABLE_HEIGHT_M = 0.16


@dataclass(frozen=True)
class Waypoint:
    x_m: float
    y_m: float
    capture_radius_m: float = 0.25

    def __post_init__(self) -> None:
        # The layout digest is the layout's content address, and evaluation
        # fails closed on a mismatch. Without this coercion the digest would
        # depend on the argument types of the authoring call: ``c1_layout(1)``
        # would hash ``x_m`` as the JSON integer ``1``, while the same layout read
        # back through ``layout_from_payload`` (which casts to float) would hash
        # ``1.0``. Canonicalising to float makes the digest depend on geometry
        # alone and survive a JSON round-trip.
        for field_name in ("x_m", "y_m", "capture_radius_m"):
            object.__setattr__(self, field_name, float(getattr(self, field_name)))

    def validate(self) -> None:
        values = np.asarray((self.x_m, self.y_m, self.capture_radius_m), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("waypoint coordinates and radius must be finite")
        if not 0.05 <= float(self.capture_radius_m) <= 0.50:
            raise ValueError("waypoint capture radius must lie in [0.05, 0.50] m")


@dataclass(frozen=True)
class ChallengeLayout:
    tier: ChallengeTier
    seed: int
    start_xy: tuple[float, float]
    start_heading_rad: float
    waypoints: tuple[Waypoint, ...]
    obstacles: tuple[AxisAlignedBox, ...] = ()
    terrain_profile: str = "flat"
    dose: tuple[tuple[str, float], ...] = ()
    course_half_width_m: float | None = None

    def __post_init__(self) -> None:
        # Canonicalise before validating, for the digest-stability reason
        # documented on ``Waypoint.__post_init__``.  ``seed`` stays an int
        # because it is an identifier, not a geometric quantity.
        object.__setattr__(
            self, "start_xy", tuple(float(value) for value in self.start_xy)
        )
        object.__setattr__(self, "start_heading_rad", float(self.start_heading_rad))
        object.__setattr__(
            self, "dose", tuple((str(name), float(value)) for name, value in self.dose)
        )
        if self.course_half_width_m is not None:
            object.__setattr__(
                self, "course_half_width_m", float(self.course_half_width_m)
            )
        if not isinstance(self.seed, bool) and isinstance(self.seed, (int, np.integer)):
            object.__setattr__(self, "seed", int(self.seed))
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.tier, ChallengeTier):
            raise ValueError("challenge tier must be a ChallengeTier")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise ValueError("challenge seed must be an integer")
        if int(self.seed) < 0:
            raise ValueError("challenge seed must be non-negative")
        start = np.asarray(self.start_xy, dtype=float)
        if start.shape != (2,) or not np.isfinite(start).all():
            raise ValueError("challenge start must contain two finite coordinates")
        if not math.isfinite(float(self.start_heading_rad)) or not (
            -math.pi <= float(self.start_heading_rad) <= math.pi
        ):
            raise ValueError("challenge start heading must be finite and lie in [-pi, pi]")
        if not self.waypoints:
            raise ValueError("challenge layout requires at least one waypoint")
        anchors = [tuple(float(value) for value in start)]
        for waypoint in self.waypoints:
            if not isinstance(waypoint, Waypoint):
                raise ValueError("challenge waypoints must be Waypoint values")
            waypoint.validate()
            target = (float(waypoint.x_m), float(waypoint.y_m))
            if math.dist(anchors[-1], target) <= float(waypoint.capture_radius_m):
                raise ValueError("a waypoint capture disc cannot contain its incoming anchor")
            anchors.append(target)
        if self.terrain_profile not in TERRAIN_PROFILES:
            raise ValueError("challenge layout uses an unknown terrain")
        dose_keys: set[str] = set()
        for row in self.dose:
            if not isinstance(row, tuple) or len(row) != 2:
                raise ValueError("challenge dose entries must be (name, value) pairs")
            name, value = row
            if not isinstance(name, str) or not name.strip():
                raise ValueError("challenge dose names must be non-empty strings")
            if name in dose_keys:
                raise ValueError(f"duplicate challenge dose key {name!r}")
            if not math.isfinite(float(value)):
                raise ValueError(f"challenge dose {name!r} must be finite")
            dose_keys.add(name)
        if self.course_half_width_m is not None:
            if not math.isfinite(float(self.course_half_width_m)) or float(
                self.course_half_width_m
            ) <= 0.0:
                raise ValueError("course half-width must be finite and positive")
            if any(
                abs(point[1]) + radius >= float(self.course_half_width_m)
                for point, radius in zip(
                    anchors,
                    (0.0, *(float(waypoint.capture_radius_m) for waypoint in self.waypoints)),
                    strict=True,
                )
            ):
                raise ValueError("start/waypoint capture discs must lie inside course walls")
        names: set[str] = set()
        for obstacle in self.obstacles:
            if not isinstance(obstacle, AxisAlignedBox):
                raise ValueError("challenge obstacles must be AxisAlignedBox values")
            obstacle.validate()
            if obstacle.name in names:
                raise ValueError(f"duplicate challenge obstacle name {obstacle.name!r}")
            names.add(obstacle.name)
            if self.course_half_width_m is not None:
                if max(abs(obstacle.bounds[2]), abs(obstacle.bounds[3])) > float(
                    self.course_half_width_m
                ) + 1e-9:
                    raise ValueError("challenge obstacle extends through a course wall")

        if self.tier in {ChallengeTier.C4, ChallengeTier.C5}:
            if self.course_half_width_m is None:
                raise ValueError("C4/C5 layouts require physical course walls")
            waypoint_x = [float(waypoint.x_m) for waypoint in self.waypoints]
            if any(after <= before for before, after in zip(waypoint_x[:-1], waypoint_x[1:])):
                raise ValueError("C4/C5 waypoint x coordinates must be strictly increasing")
            gates: dict[str, list[AxisAlignedBox]] = {}
            for obstacle in self.obstacles:
                if obstacle.kind == "aperture_gate":
                    gates.setdefault(obstacle.name.rsplit("_", 1)[0], []).append(obstacle)
            for station, sides in gates.items():
                if len(sides) != 2:
                    raise ValueError(
                        f"aperture station {station!r} must contain exactly two sides"
                    )
                lower, upper = sorted(sides, key=lambda side: side.center_xy[1])
                if not math.isclose(
                    lower.center_xy[0], upper.center_xy[0], abs_tol=1e-9
                ) or not math.isclose(
                    lower.half_size_xy[0], upper.half_size_xy[0], abs_tol=1e-9
                ):
                    raise ValueError("aperture sides must share one crossing plane")
                if lower.bounds[3] >= upper.bounds[2]:
                    raise ValueError("aperture sides must leave a positive opening")
                if not math.isclose(
                    lower.bounds[2], -float(self.course_half_width_m), abs_tol=1e-9
                ) or not math.isclose(
                    upper.bounds[3], float(self.course_half_width_m), abs_tol=1e-9
                ):
                    raise ValueError("aperture sides must seal against both course walls")

    def payload(self) -> dict[str, object]:
        self.validate()
        return {
            "tier": self.tier.value,
            "seed": self.seed,
            "start_xy": list(self.start_xy),
            "start_heading_rad": self.start_heading_rad,
            "waypoints": [asdict(waypoint) for waypoint in self.waypoints],
            "obstacles": [asdict(obstacle) for obstacle in self.obstacles],
            "terrain_profile": self.terrain_profile,
            "dose": dict(self.dose),
            "course_half_width_m": self.course_half_width_m,
        }

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(
                self.payload(), sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()


def layout_from_payload(payload: dict[str, object]) -> ChallengeLayout:
    """Rebuild and validate an immutable layout from a JSON manifest."""
    if not isinstance(payload, dict):
        raise ValueError("challenge layout payload must be a JSON object")
    try:
        dose_payload = payload.get("dose", {})
        if not isinstance(dose_payload, dict):
            raise ValueError("challenge layout dose must be a JSON object")
        layout = ChallengeLayout(
            tier=ChallengeTier(str(payload["tier"])),
            seed=int(payload["seed"]),
            start_xy=tuple(float(value) for value in payload["start_xy"]),
            start_heading_rad=float(payload["start_heading_rad"]),
            waypoints=tuple(
                Waypoint(
                    x_m=float(row["x_m"]),
                    y_m=float(row["y_m"]),
                    capture_radius_m=float(row.get("capture_radius_m", 0.25)),
                )
                for row in payload["waypoints"]
            ),
            obstacles=tuple(
                AxisAlignedBox(
                    name=str(row["name"]),
                    center_xy=tuple(float(value) for value in row["center_xy"]),
                    half_size_xy=tuple(float(value) for value in row["half_size_xy"]),
                    height_m=float(row["height_m"]),
                    kind=str(row.get("kind", "tall_block")),
                )
                for row in payload.get("obstacles", [])
            ),
            terrain_profile=str(payload.get("terrain_profile", "flat")),
            dose=tuple((str(key), float(value)) for key, value in dose_payload.items()),
            course_half_width_m=(
                None
                if payload.get("course_half_width_m") is None
                else float(payload["course_half_width_m"])
            ),
        )
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError("invalid challenge layout payload") from exc
    layout.validate()
    return layout


def c1_layout(distance_m: float, *, seed: int = 0) -> ChallengeLayout:
    if not math.isfinite(float(distance_m)) or not 1.0 <= distance_m <= 6.0:
        raise ValueError("C1 distance dose must lie in [1, 6] m")
    return ChallengeLayout(
        tier=ChallengeTier.C1,
        seed=seed,
        start_xy=(0.0, 0.0),
        start_heading_rad=0.0,
        waypoints=(Waypoint(distance_m, 0.0),),
        dose=(("distance_m", float(distance_m)),),
    )


# The ten signed angle doses fixed in advance.
C2_REGISTERED_ANGLES_DEGREES: frozenset[float] = frozenset(
    {-90.0, -60.0, -45.0, -30.0, -15.0, 15.0, 30.0, 45.0, 60.0, 90.0}
)

# One-time extension of the C2 sweep beyond +-90 deg.
#
# The tier saturates on the original range: the strongest architecture reaches
# the waypoint in 100% of rollouts at every angle up to 90 deg, so its
# dose-response curve never crosses 50%, `theta50` is not estimable, and the
# double-bracket check fails its anti-ceiling test. Extending the sweep at both
# ends is cheap because tier evaluation is inference-only on trained policies.
#
# The extension only adds doses; it never removes or reweights an original one,
# and C2_REGISTERED_ANGLES_DEGREES stays available so an analysis can report the
# original range alone. Angles beyond 90 deg require the robot to turn through
# and past lateral, which is strictly harder, as a ceiling requires.
C2_EXTENSION_ANGLES_DEGREES: frozenset[float] = frozenset(
    {-180.0, -150.0, -120.0, 120.0, 150.0, 180.0}
)

C2_ALL_ANGLES_DEGREES: frozenset[float] = (
    C2_REGISTERED_ANGLES_DEGREES | C2_EXTENSION_ANGLES_DEGREES
)


def c2_layout(
    angle_degrees: float,
    *,
    radius_m: float = 3.0,
    seed: int = 0,
    allow_extension: bool = False,
) -> ChallengeLayout:
    """Build a C2 diagonal-waypoint layout at a signed turn angle.

    ``allow_extension`` must be set explicitly to use a dose outside
    ``C2_REGISTERED_ANGLES_DEGREES``. Defaulting it to ``False`` means an
    extension dose cannot enter an analysis by accident.
    """
    allowed = C2_ALL_ANGLES_DEGREES if allow_extension else C2_REGISTERED_ANGLES_DEGREES
    if float(angle_degrees) not in allowed:
        raise ValueError(
            "C2 angle must be one of the registered signed doses"
            + ("" if allow_extension else "; pass allow_extension=True for the disclosed extension")
        )
    if not math.isfinite(float(radius_m)) or float(radius_m) <= 0.50:
        raise ValueError("C2 radius must be finite and greater than 0.50 m")
    angle = math.radians(angle_degrees)
    return ChallengeLayout(
        tier=ChallengeTier.C2,
        seed=seed,
        start_xy=(0.0, 0.0),
        start_heading_rad=0.0,
        waypoints=(Waypoint(radius_m * math.cos(angle), radius_m * math.sin(angle)),),
        dose=(("angle_degrees", float(angle_degrees)),),
    )


C3_REGISTERED_MAXIMUM_GAP_M = 1.0
# Capped below 2 x corridor_half_width_m: a wider gap leaves no obstacle at all.
C3_EXTENDED_MAXIMUM_GAP_M = 1.6


def c3_layout(
    height_m: float,
    gap_width_m: float,
    *,
    seed: int = 0,
    corridor_half_width_m: float = 1.0,
    allow_extension: bool = False,
) -> ChallengeLayout:
    if not np.isfinite((height_m, gap_width_m, corridor_half_width_m)).all():
        raise ValueError("C3 geometry must be finite")
    # One-time extension of the C3 gap range.
    #
    # The bypass doses (height 0.40 m, gap swept) are the only place in the suite
    # where a real obstacle and non-zero success coexist; every climb-only dose
    # is floored because foot clearance is zero at any bar height. On the
    # original gap range measured capability rises 0.2% -> 6.8% -> 15.8% -> 47.0%
    # across gaps 0.50..1.00 m and never crosses 50%, so g50 is not estimable and
    # the anti-floor test cannot pass. Extending the gap lets that curve bracket
    # 50%. The corridor bounds it: a gap wider than twice the corridor half-width
    # is not a gap but an absent obstacle.
    upper_gap = (
        C3_EXTENDED_MAXIMUM_GAP_M if allow_extension else C3_REGISTERED_MAXIMUM_GAP_M
    )
    if not 0.0 <= height_m <= 0.40 or not 0.0 <= gap_width_m <= upper_gap:
        raise ValueError("C3 height or gap dose lies outside the registered range")
    if corridor_half_width_m <= 0.40 or gap_width_m > 2.0 * corridor_half_width_m:
        raise ValueError("C3 corridor is invalid or narrower than its declared gap")
    bar_x = 1.5
    # g50 is a horizontal-clearance endpoint, so its 0.40 m reference station
    # must be an unjumpable, two-post aperture rather than a short solid bar
    # that can be climbed or clipped.  The crossed h* grid remains the intended
    # climb-versus-bypass affordance and therefore keeps one finite-height bar.
    if height_m == 0.40 and gap_width_m > 0.0:
        maximum_offset = max(
            0.0, corridor_half_width_m - gap_width_m / 2.0 - 0.12
        )
        sign = -1.0 if bool(np.random.default_rng(seed).integers(0, 2)) else 1.0
        opening_center = sign * min(0.25, maximum_offset)
        spans = (
            (-corridor_half_width_m, opening_center - gap_width_m / 2.0),
            (opening_center + gap_width_m / 2.0, corridor_half_width_m),
        )
        obstacles = tuple(
            AxisAlignedBox(
                name=f"c3_gate_{index}",
                center_xy=(bar_x, (lower + upper) / 2.0),
                half_size_xy=(0.12, (upper - lower) / 2.0),
                height_m=1.0,
                kind="aperture_gate",
            )
            for index, (lower, upper) in enumerate(spans)
        )
    else:
        solid_width = 2.0 * corridor_half_width_m - gap_width_m
        # The gap side is seed-randomised and recorded, preventing route-side
        # cherry picking in the crossed climb-versus-bypass grid.
        gap_left = bool(np.random.default_rng(seed).integers(0, 2))
        center_y = (-1.0 if gap_left else 1.0) * gap_width_m / 2.0
        obstacles = (
            AxisAlignedBox(
                name="c3_bar",
                center_xy=(bar_x, center_y),
                half_size_xy=(0.12, solid_width / 2.0),
                height_m=height_m,
                kind="low_bar" if height_m <= 0.16 else "tall_bar",
            ),
        )
    return ChallengeLayout(
        tier=ChallengeTier.C3,
        seed=seed,
        start_xy=(0.0, 0.0),
        start_heading_rad=0.0,
        waypoints=(Waypoint(3.0, 0.0),),
        obstacles=obstacles,
        dose=(("height_m", float(height_m)), ("gap_width_m", float(gap_width_m))),
        course_half_width_m=corridor_half_width_m,
    )


def course_boundary_boxes(layout: ChallengeLayout) -> tuple[AxisAlignedBox, ...]:
    """Return the two physical walls for a bounded C3-C5 course."""
    if layout.course_half_width_m is None:
        return ()
    x_values = [layout.start_xy[0], *(waypoint.x_m for waypoint in layout.waypoints)]
    minimum_x, maximum_x = min(x_values) - 0.45, max(x_values) + 0.45
    center_x = (minimum_x + maximum_x) / 2.0
    half_length = (maximum_x - minimum_x) / 2.0
    return tuple(
        AxisAlignedBox(
            name=f"boundary_{side}",
            center_xy=(center_x, sign * (layout.course_half_width_m + 0.04)),
            half_size_xy=(half_length, 0.04),
            # A boundary must not become a learned jump/bypass shortcut. One
            # metre stays far above the trunk of either supported robot
            # throughout the admissible motion-quality envelope.
            height_m=1.00,
            kind="boundary",
        )
        for side, sign in (("left", 1.0), ("right", -1.0))
    )


def _blocked(point: tuple[float, float], obstacles: Iterable[AxisAlignedBox], radius: float) -> bool:
    x, y = point
    for obstacle in obstacles:
        lower_x, upper_x, lower_y, upper_y = obstacle.bounds
        if lower_x - radius <= x <= upper_x + radius and lower_y - radius <= y <= upper_y + radius:
            return True
    return False


def blocking_obstacles(layout: ChallengeLayout) -> tuple[AxisAlignedBox, ...]:
    """Obstacles the robot must route around, excluding steppable curbs.

    See ``STEPPABLE_OBSTACLE_KINDS``.  A steppable kind that somehow exceeds
    ``MAXIMUM_STEPPABLE_HEIGHT_M`` is treated as blocking rather than silently
    assumed crossable, so a geometry bug can never make a wall look traversable.
    """
    return tuple(
        obstacle
        for obstacle in layout.obstacles
        if not (
            obstacle.kind in STEPPABLE_OBSTACLE_KINDS
            and float(obstacle.height_m) <= MAXIMUM_STEPPABLE_HEIGHT_M
        )
    )


def geometric_plan(
    layout: ChallengeLayout,
    *,
    body_radius_m: float = 0.22,
    resolution_m: float = 0.10,
    # x lower bound reaches behind the start pose so that C2 extension doses
    # (angles past +-90 deg place the waypoint at negative x) are inside the
    # planning window; y bounds already cover the +-3.0 m lateral extreme.
    bounds: tuple[float, float, float, float] = (-3.6, 7.0, -3.6, 3.6),
) -> list[tuple[float, float]] | None:
    """A* over inflated obstacle footprints; returns None for floored layouts.

    Steppable curbs are excluded from the footprint (``blocking_obstacles``), so
    the returned route crosses them instead of detouring. This lets the route
    serve as the ``shortest_feasible_path`` denominator of path efficiency on a
    course where stepping over is the intended behaviour.
    """
    layout.validate()
    if not np.isfinite((resolution_m, body_radius_m, *bounds)).all():
        raise ValueError("planner inputs must be finite")
    if resolution_m <= 0.0 or body_radius_m <= 0.0:
        raise ValueError("planner resolution and body radius must be positive")
    obstacles = blocking_obstacles(layout)
    min_x, max_x, min_y, max_y = bounds
    # A route outside the search window raises instead of being clamped. A
    # clamped search would return None, the same value that means "geometry
    # blocks the route", so a long empty corridor would be reported as
    # unsolvable with no diagnostic.
    route_x = [layout.start_xy[0], *(waypoint.x_m for waypoint in layout.waypoints)]
    route_y = [layout.start_xy[1], *(waypoint.y_m for waypoint in layout.waypoints)]
    if min(route_x) < min_x or max(route_x) > max_x or min(route_y) < min_y or max(route_y) > max_y:
        raise ValueError(
            "challenge route leaves the planner search window "
            f"x={bounds[0]}..{bounds[1]}, y={bounds[2]}..{bounds[3]}; "
            f"route spans x={min(route_x):.2f}..{max(route_x):.2f}, "
            f"y={min(route_y):.2f}..{max(route_y):.2f}. "
            "Widen `bounds` for a longer course rather than reading None as unsolvable."
        )
    if layout.course_half_width_m is not None:
        course_x = [layout.start_xy[0], *(waypoint.x_m for waypoint in layout.waypoints)]
        min_x = max(min_x, min(course_x) - 0.40)
        max_x = min(max_x, max(course_x) + 0.40)
        min_y = max(min_y, -layout.course_half_width_m + body_radius_m)
        max_y = min(max_y, layout.course_half_width_m - body_radius_m)
        if min_y >= max_y:
            return None

    def cell(point: tuple[float, float]) -> tuple[int, int]:
        return (
            int(round((point[0] - min_x) / resolution_m)),
            int(round((point[1] - min_y) / resolution_m)),
        )

    def point(index: tuple[int, int]) -> tuple[float, float]:
        return min_x + index[0] * resolution_m, min_y + index[1] * resolution_m

    def plan_segment(
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        goal_radius_m: float,
    ):
        start, goal = cell(start_xy), cell(goal_xy)
        frontier: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
        cost = {start: 0.0}
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        neighbours = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        while frontier:
            _priority, current = heapq.heappop(frontier)
            if math.dist(point(current), goal_xy) <= goal_radius_m:
                path = [point(current)]
                while current != start:
                    current = parent[current]
                    path.append(point(current))
                return list(reversed(path))
            for dx, dy in neighbours:
                candidate = current[0] + dx, current[1] + dy
                candidate_point = point(candidate)
                if not (min_x <= candidate_point[0] <= max_x and min_y <= candidate_point[1] <= max_y):
                    continue
                if _blocked(candidate_point, obstacles, body_radius_m):
                    continue
                # Endpoint-only diagonal tests let a grid path cut through an
                # inflated box corner.  Both orthogonal side cells must also be
                # free before a diagonal transition is geometrically valid.
                if dx and dy:
                    side_points = (
                        point((current[0] + dx, current[1])),
                        point((current[0], current[1] + dy)),
                    )
                    if any(
                        _blocked(side, obstacles, body_radius_m)
                        for side in side_points
                    ):
                        continue
                candidate_cost = cost[current] + math.hypot(dx, dy)
                if candidate_cost >= cost.get(candidate, math.inf):
                    continue
                cost[candidate] = candidate_cost
                parent[candidate] = current
                heuristic = math.hypot(candidate[0] - goal[0], candidate[1] - goal[1])
                heapq.heappush(frontier, (candidate_cost + heuristic, candidate))
        return None

    path: list[tuple[float, float]] = [layout.start_xy]
    current = layout.start_xy
    for waypoint in layout.waypoints:
        segment = plan_segment(
            current,
            (waypoint.x_m, waypoint.y_m),
            waypoint.capture_radius_m,
        )
        if segment is None:
            return None
        path.extend(segment[1:])
        current = segment[-1]
    return path


def _polyline_point(polyline, arc_targets):
    """Return (point, unit tangent) at each arc-length along a polyline."""
    segments = []
    total = 0.0
    for a, b in zip(polyline[:-1], polyline[1:]):
        length = math.dist(a, b)
        segments.append((total, length, a, b))
        total += length
    results = []
    for target in arc_targets:
        target = min(max(target, 0.0), total)
        for base, length, a, b in segments:
            if target <= base + length or (base, length, a, b) == segments[-1]:
                t = 0.0 if length <= 1e-9 else (target - base) / length
                point = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                tangent = ((b[0] - a[0]) / max(length, 1e-9), (b[1] - a[1]) / max(length, 1e-9))
                results.append((point, tangent))
                break
    return results, total


def _keeps_clear_of_points(candidate, points, clearance_m):
    """True when every point stays a robot-radius away from the box surface."""
    lower_x, upper_x, lower_y, upper_y = candidate.bounds
    for x, y in points:
        dx = max(lower_x - x, 0.0, x - upper_x)
        dy = max(lower_y - y, 0.0, y - upper_y)
        if math.hypot(dx, dy) < clearance_m:
            return False
    return True


def _boxes_clear(candidate, placed, margin_m):
    """True when a candidate box keeps a margin from every placed box."""
    lower_x, upper_x, lower_y, upper_y = candidate.bounds
    for box in placed:
        other_lower_x, other_upper_x, other_lower_y, other_upper_y = box.bounds
        if (lower_x - margin_m < other_upper_x and upper_x + margin_m > other_lower_x
                and lower_y - margin_m < other_upper_y and upper_y + margin_m > other_lower_y):
            return False
    return True


def _maximum_gate_offset_m(
    corridor_half_width_m: float, aperture_m: float, *, minimum_solid_m: float = 0.35
) -> float:
    """Largest lateral gate-opening offset that keeps both solid sides real.

    ``ChallengeLayout.validate`` requires each aperture side to seal against its
    course wall, and the generator drops a side thinner than 0.10 m.  A side
    also has to be wide enough to actually block, so the bound here keeps
    ``minimum_solid_m`` of structure on both sides of the opening.  Returns 0.0
    when the aperture is too wide to offset at all, which keeps the caller's
    ``rng.uniform(-0.0, 0.0)`` well defined.
    """
    slack = corridor_half_width_m - aperture_m / 2.0 - minimum_solid_m
    return float(max(slack, 0.0))


def c4_layout(
    clutter_per_m: float,
    minimum_aperture_m: float,
    *,
    seed: int,
    waypoint_count: int = 4,
    low_bar_gap_m: float = 0.0,
) -> ChallengeLayout:
    """Gauntlet layout with obstacles distributed along the waypoint route.

    Obstacles are placed by arc length on the start-to-waypoint polyline rather
    than at uniform random x, so a high clutter dose spreads difficulty along
    the whole course instead of stacking several objects at one station.  A
    separation margin keeps footprints from merging into a single wall, which
    would make the declared object count meaningless.
    """
    if not math.isfinite(float(clutter_per_m)) or not 0.0 <= clutter_per_m <= 1.5:
        raise ValueError("C4 clutter dose must lie in [0, 1.5] objects/m")
    if not math.isfinite(float(minimum_aperture_m)) or not 0.80 <= minimum_aperture_m <= 1.2:
        raise ValueError("C4 aperture dose must lie in [0.80, 1.2] m")
    if isinstance(waypoint_count, bool) or not isinstance(waypoint_count, int) or waypoint_count < 4:
        raise ValueError("C4 requires at least four waypoint legs")
    corridor_half_width_m = 1.6
    waypoints = tuple(
        Waypoint(1.0 + index * 1.8, (0.75 if index % 2 == 0 else -0.75))
        for index in range(waypoint_count)
    )
    polyline = [(0.0, 0.0), *((waypoint.x_m, waypoint.y_m) for waypoint in waypoints)]
    base_separation_margin_m = 0.20
    # A waypoint must stay reachable: no obstacle may sit on or beside one.
    keepout_points = [(0.0, 0.0), *((w.x_m, w.y_m) for w in waypoints)]
    waypoint_clearance_m = 0.35

    all_segments = list(zip(polyline[:-1], polyline[1:]))
    # The first leg is the approach: leaving it clear gives the robot room to
    # reach a steady gait before it meets anything.
    segments = all_segments[1:] if len(all_segments) > 1 else all_segments
    _, path_length = _polyline_point(polyline, [0.0])
    # The 0/.4/.8/1.2 clutter doses must remain physically distinct. Three
    # well-spaced stations fit on every post-approach leg; a two-station cap
    # would collapse both upper doses onto the same six-object geometry.
    obstacle_count = min(int(round(path_length * clutter_per_m)), 3 * len(segments))
    # Obstacles are assigned round-robin to the legs between waypoints and
    # spaced evenly within their leg, so clutter grows along the whole route
    # instead of stacking at one station, and no waypoint is ever buried.
    assignment: list[list[int]] = [[] for _ in segments]
    for index in range(obstacle_count):
        assignment[index % len(segments)].append(index)

    # Generation is one-off CPU work, so a generous retry budget is far
    # cheaper than a dose that cannot be realised. Some seeds at the top
    # clutter dose need more than 64 attempts.
    placement_attempts = 256
    for attempt in range(placement_attempts):
        rng = np.random.default_rng(seed + 1000 * attempt)
        separation_margin_m = base_separation_margin_m * (0.85 ** (attempt // 12))
        obstacles: list[AxisAlignedBox] = []
        failed = False
        for segment_index, (a, b) in enumerate(segments):
            members = assignment[segment_index]
            for slot, obstacle_index in enumerate(members):
                placed = False
                for _ in range(40):
                    span = 0.75 / max(len(members), 1)
                    base = 0.125 + span * (slot + 0.5)
                    # +/-0.045 of a leg keeps stations in their assigned order
                    # and inside the 0.125-0.875 band that preserves waypoint
                    # clearance, while giving the retry loop room to move a
                    # blocked slot. A jitter under about 4 cm cannot escape a
                    # bad start.
                    fraction = float(np.clip(base + rng.uniform(-0.045, 0.045), 0.125, 0.875))
                    point = (a[0] + fraction * (b[0] - a[0]), a[1] + fraction * (b[1] - a[1]))
                    # Mix obstacle types within legs. Cycling on the obstacle
                    # index alone would put every low bar of a dense course on
                    # one leg, every block on another, and every gate on the
                    # final leg.
                    obstacle_type = ("low_bar", "tall_block", "aperture_gate")[(segment_index + slot) % 3]
                    if obstacle_type == "aperture_gate":
                        # Each side reaches the physical course wall. Leaving
                        # space around the outside turns the aperture dose into
                        # a bypass-choice dose and lets a rollout score without
                        # ever fitting through the declared gap.
                        #
                        # The opening is offset laterally. A gate that is always
                        # centred never asks the robot to commit left or right,
                        # which is the signal the turn-symmetry probe needs. The
                        # offset is seeded, so it is reproducible, and bounded so
                        # both solid sides stay wider than the 0.10 m the
                        # sealing check below requires.
                        gate_center_y = float(
                            rng.uniform(
                                -_maximum_gate_offset_m(
                                    corridor_half_width_m, minimum_aperture_m
                                ),
                                _maximum_gate_offset_m(
                                    corridor_half_width_m, minimum_aperture_m
                                ),
                            )
                        )
                        pairs = (
                            (-corridor_half_width_m, gate_center_y - minimum_aperture_m / 2.0),
                            (gate_center_y + minimum_aperture_m / 2.0, corridor_half_width_m),
                        )
                        candidates = [AxisAlignedBox(
                            name=f"c4_gate_{obstacle_index}_{k}",
                            center_xy=(point[0], (lo + hi) / 2.0),
                            half_size_xy=(0.13, (hi - lo) / 2.0),
                            # The gate is too tall to jump: success means
                            # fitting through the declared horizontal opening.
                            height_m=1.00, kind="aperture_gate")
                            for k, (lo, hi) in enumerate(pairs) if hi - lo > 0.10]
                    elif obstacle_type == "low_bar":
                        # A curb spanning the full corridor, so stepping over is
                        # the only way past it. A narrower bar would leave enough
                        # free corridor beside it (the widest supported robot
                        # needs only 0.68 m) to walk around for a negligible
                        # detour, so the class would measure nothing and only
                        # inflate the clutter dose. Spanning the corridor makes
                        # the step-over affordance identical for both bodies.
                        # The height stays inside MAXIMUM_STEPPABLE_HEIGHT_M so
                        # the planner keeps treating it as crossable.
                        #
                        # Variant with low_bar_gap_m > 0. Measured foot clearance
                        # is 0% at every bar height, including 0.08 m, under both
                        # a naive and a support-gated clearance reward, so a
                        # corridor-spanning bar acts as a wall and the C4
                        # obstacle doses floor at 0% capability. `geometric_plan`
                        # does not catch this, because it excludes steppable
                        # curbs from the blocking footprint and so certifies
                        # these layouts as solvable.
                        #
                        # Opening a lateral gap restores a real traversal choice
                        # (go around rather than climb), the mode that produces
                        # signal (C3's bypass doses reach 99% capability at a
                        # 1.60 m gap). The clutter-density dose, which C4's
                        # progress-ratio and k50 statistics sweep, is unchanged.
                        # The default 0.0 keeps the full-span geometry.
                        bar_gap = float(low_bar_gap_m)
                        if bar_gap > 0.0:
                            # Seeded offset, bounded so both solid sides stay
                            # present; a gap pinned to the centreline would never
                            # ask the robot to commit left or right.
                            max_offset = max(
                                0.0, corridor_half_width_m - bar_gap / 2.0 - 0.10
                            )
                            gap_center_y = float(rng.uniform(-max_offset, max_offset))
                            spans = (
                                (-corridor_half_width_m, gap_center_y - bar_gap / 2.0),
                                (gap_center_y + bar_gap / 2.0, corridor_half_width_m),
                            )
                            bar_height = float(rng.choice((0.08, 0.14)))
                            candidates = [
                                AxisAlignedBox(
                                    name=f"c4_low_bar_{obstacle_index}_{k}",
                                    center_xy=(point[0], (lo + hi) / 2.0),
                                    half_size_xy=(0.12, (hi - lo) / 2.0),
                                    height_m=bar_height,
                                    kind="low_bar",
                                )
                                for k, (lo, hi) in enumerate(spans)
                                if hi - lo > 1e-6
                            ]
                        else:
                            candidates = [AxisAlignedBox(
                                name=f"c4_low_bar_{obstacle_index}",
                                center_xy=(point[0], 0.0),
                                half_size_xy=(0.12, corridor_half_width_m),
                                height_m=float(rng.choice((0.08, 0.14))), kind="low_bar")]
                    else:
                        # A tall block is offset to one side of the route, so the
                        # robot must deviate around it rather than stop.
                        #
                        # At three stations per leg the stations are only 0.45 m
                        # apart in x, so the footprint and offset are kept small.
                        # The offset is applied in world y, not along the leg
                        # normal: on a diagonal leg that normal has an
                        # x-component of 0.64, so a "lateral" offset along it
                        # would slide the block along the route into the
                        # neighbouring low bar or gate and break placement at
                        # high clutter. Stations are defined by their x
                        # position; a pure y offset keeps the station in place
                        # and still puts the block to one side.
                        side = -1.0 if rng.integers(0, 2) == 0 else 1.0
                        offset = float(rng.uniform(0.26, 0.40)) * side
                        candidates = [AxisAlignedBox(
                            name=f"c4_tall_block_{obstacle_index}",
                            center_xy=(point[0], float(np.clip(point[1] + offset, -0.82, 0.82))),
                            half_size_xy=(float(rng.uniform(0.09, 0.12)), float(rng.uniform(0.20, 0.30))),
                            height_m=0.45, kind="tall_block")]
                    if candidates and all(
                            _boxes_clear(box, obstacles, separation_margin_m)
                            and _keeps_clear_of_points(box, keepout_points, waypoint_clearance_m)
                            for box in candidates):
                        obstacles.extend(candidates)
                        placed = True
                        break
                if not placed:
                    failed = True
                    break
            if failed:
                break
        if failed:
            continue
        if obstacle_count and not obstacles:
            continue
        layout = ChallengeLayout(
            tier=ChallengeTier.C4,
            seed=seed,
            start_xy=(0.0, 0.0),
            start_heading_rad=0.0,
            waypoints=waypoints,
            obstacles=tuple(obstacles),
            dose=(("clutter_per_m", float(clutter_per_m)),
                  ("minimum_aperture_m", float(minimum_aperture_m)),
                  ("realised_object_count", float(obstacle_count)),
                  ("realised_clutter_per_m", float(obstacle_count / path_length))),
            course_half_width_m=corridor_half_width_m,
        )
        # Solvability is monotone in the inflated footprint, so the widest
        # supported robot is the conservative generator-time guard.
        if geometric_plan(layout, body_radius_m=0.34) is not None:
            return layout
    raise RuntimeError(
        f"failed to generate a solvable C4 layout after {placement_attempts} attempts "
        f"(clutter={clutter_per_m}, aperture={minimum_aperture_m}, seed={seed})"
    )


def c5_layout(c4: ChallengeLayout, terrain_profile: str) -> ChallengeLayout:
    c4.validate()
    if c4.tier is not ChallengeTier.C4:
        raise ValueError("C5 must bind a frozen C4 layout")
    if terrain_profile not in TERRAIN_PROFILES:
        raise ValueError(f"unknown C5 terrain {terrain_profile!r}")
    return ChallengeLayout(
        tier=ChallengeTier.C5,
        seed=c4.seed,
        start_xy=c4.start_xy,
        start_heading_rad=c4.start_heading_rad,
        waypoints=c4.waypoints,
        obstacles=c4.obstacles,
        terrain_profile=terrain_profile,
        dose=(*c4.dose, ("terrain_index", float(TERRAIN_PROFILES.index(terrain_profile)))),
        course_half_width_m=c4.course_half_width_m,
    )


def challenge_training_layout(seed: int, terrain_profile: str = "flat") -> ChallengeLayout:
    """Obstacle-exposure layout disjoint from all seed-0..9 evaluation scenes."""
    if terrain_profile not in TERRAIN_PROFILES:
        raise ValueError(f"unknown training terrain {terrain_profile!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError("training layout seed must be a non-negative integer")
    base = c4_layout(0.8, 0.90, seed=10_000 + int(seed))
    layout = ChallengeLayout(
        tier=ChallengeTier.C4,
        seed=10_000 + int(seed),
        start_xy=base.start_xy,
        start_heading_rad=base.start_heading_rad,
        waypoints=base.waypoints,
        obstacles=base.obstacles,
        terrain_profile="flat",
        dose=(("training_only", 1.0),),
        course_half_width_m=base.course_half_width_m,
    )
    return layout if terrain_profile == "flat" else c5_layout(layout, terrain_profile)


__all__ = [
    "ChallengeLayout",
    "ChallengeTier",
    "TERRAIN_PROFILES",
    "Waypoint",
    "c1_layout",
    "c2_layout",
    "c3_layout",
    "c4_layout",
    "c5_layout",
    "course_boundary_boxes",
    "challenge_training_layout",
    "geometric_plan",
    "layout_from_payload",
]
