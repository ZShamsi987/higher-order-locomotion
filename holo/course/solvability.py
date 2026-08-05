"""Geometric solvability check for challenge layouts.

A tier that scores zero everywhere is either a capability result (the policy cannot
do the task) or an invalid instrument (the layout is geometrically impossible). This
module separates the two before a sweep runs. The body is a disc of ``body_radius_m``
in the horizontal plane and obstacles are axis-aligned boxes; each layout gets one of
three verdicts: ``PASSABLE_BYPASS`` (a corridor at least ``2 * body_radius_m`` wide
exists), ``REQUIRES_CLIMB`` (the only route is over a steppable obstacle, so success
depends on foot clearance, which is not modelled here), or ``IMPASSABLE`` (the
obstacle blocks the width and is taller than the steppable limit). Contact and
individual legs are not simulated, so this is a necessary condition only.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping, Sequence


class Solvability(str, Enum):
    """Geometric verdict for one obstacle or one layout."""

    PASSABLE_BYPASS = "passable_bypass"
    REQUIRES_CLIMB = "requires_climb"
    IMPASSABLE = "impassable"

    def is_scorable(self) -> bool:
        """Whether a dose with this verdict may enter an architecture comparison.

        An impassable dose is an invalid instrument, not a hard one: it produces a
        guaranteed zero regardless of the policy, so including it in a contrast
        adds no information and dilutes any real effect toward zero.
        """
        return self is not Solvability.IMPASSABLE


@dataclass(frozen=True)
class ObstacleClearanceRequirement:
    """What one obstacle demands of the robot."""

    name: str
    kind: str
    height_m: float
    widest_free_corridor_m: float
    verdict: Solvability

    def describe(self) -> str:
        if self.verdict is Solvability.PASSABLE_BYPASS:
            return (
                f"{self.name}: bypass via a {self.widest_free_corridor_m:.2f} m corridor"
            )
        if self.verdict is Solvability.REQUIRES_CLIMB:
            return f"{self.name}: no bypass; must clear {self.height_m:.2f} m"
        return (
            f"{self.name}: spans the course at {self.height_m:.2f} m, "
            "above the steppable limit, impassable"
        )


@dataclass(frozen=True)
class LayoutSolvability:
    """Aggregate verdict for a whole layout."""

    verdict: Solvability
    obstacles: tuple[ObstacleClearanceRequirement, ...]
    maximum_required_clearance_m: float
    narrowest_required_corridor_m: float

    @property
    def blocking(self) -> tuple[ObstacleClearanceRequirement, ...]:
        """The obstacles responsible for the aggregate verdict."""
        return tuple(
            obstacle for obstacle in self.obstacles if obstacle.verdict is self.verdict
        )

    def summary(self) -> str:
        lines = [
            f"layout verdict: {self.verdict.value}",
            f"  maximum clearance required: {self.maximum_required_clearance_m:.3f} m",
            f"  narrowest corridor required: {self.narrowest_required_corridor_m:.3f} m",
        ]
        lines.extend(f"  {obstacle.describe()}" for obstacle in self.obstacles)
        return "\n".join(lines)


def _widest_free_corridor(
    centre_y: float, half_extent_y: float, course_half_width_m: float
) -> float:
    """Widest clear lateral gap beside an obstacle, in metres.

    The obstacle occupies ``[centre_y - half_extent_y, centre_y + half_extent_y]``
    within a course spanning ``[-course_half_width_m, +course_half_width_m]``.
    Whichever side leaves more room is the corridor a robot would use; a negative
    result is clamped to zero because an obstacle overhanging the wall does not
    create negative space.
    """
    left = course_half_width_m - (centre_y + half_extent_y)
    right = (centre_y - half_extent_y) + course_half_width_m
    return max(0.0, left, right)


def assess_obstacle(
    obstacle: Mapping[str, object],
    *,
    course_half_width_m: float,
    body_radius_m: float,
    maximum_steppable_height_m: float,
) -> ObstacleClearanceRequirement:
    """Classify a single obstacle record.

    Parameters
    ----------
    obstacle:
        A layout obstacle with ``name``, ``kind``, ``height_m``, ``center_xy``
        and ``half_size_xy``.
    body_radius_m:
        Leg-inclusive navigation radius. The required corridor is twice this,
        because the whole body must fit inside the gap.
    maximum_steppable_height_m:
        Above this, an obstacle cannot be stepped over by this body at all.
    """
    name = str(obstacle.get("name", "<unnamed>"))
    kind = str(obstacle.get("kind", "<unknown>"))
    height = float(obstacle.get("height_m", 0.0))  # type: ignore[arg-type]
    centre = obstacle.get("center_xy", (0.0, 0.0))
    half_size = obstacle.get("half_size_xy", (0.0, 0.0))
    centre_y = float(centre[1])  # type: ignore[index]
    half_extent_y = float(half_size[1])  # type: ignore[index]

    corridor = _widest_free_corridor(centre_y, half_extent_y, course_half_width_m)
    required_corridor = 2.0 * body_radius_m

    if corridor >= required_corridor:
        verdict = Solvability.PASSABLE_BYPASS
    elif height <= maximum_steppable_height_m:
        verdict = Solvability.REQUIRES_CLIMB
    else:
        verdict = Solvability.IMPASSABLE

    return ObstacleClearanceRequirement(
        name=name,
        kind=kind,
        height_m=height,
        widest_free_corridor_m=corridor,
        verdict=verdict,
    )


def _widest_free_lane(
    occupied: Sequence[tuple[float, float]], course_half_width_m: float
) -> float:
    """Widest free lateral gap left by a set of obstacles at one station.

    ``assess_obstacle`` answers the same question for one obstacle at a time, which
    is not sufficient: two obstacles can each leave a generous corridor on their own
    side and still leave no continuous lane between them. The C3 aperture gates have
    this shape (two posts with a 0.20 m slot between them), and a per-obstacle check
    would wrongly call them PASSABLE_BYPASS.
    """
    merged: list[list[float]] = []
    for lower, upper in sorted(occupied):
        if merged and lower <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], upper)
        else:
            merged.append([lower, upper])
    widest = 0.0
    cursor = -course_half_width_m
    for lower, upper in merged:
        widest = max(widest, min(lower, course_half_width_m) - cursor)
        cursor = max(cursor, min(upper, course_half_width_m))
    return max(0.0, widest, course_half_width_m - cursor)


def _station_verdicts(
    obstacles: Sequence[Mapping[str, object]],
    *,
    course_half_width_m: float,
    body_radius_m: float,
    maximum_steppable_height_m: float,
) -> tuple[Solvability, float, float]:
    """Sweep longitudinal stations and return ``(verdict, clearance, lane)``.

    A route must get through every longitudinal station, and at a station the
    obstacles active there block jointly, not one at a time. The sweep evaluates
    the free lane through the union of the active footprints, first counting only
    the obstacles too tall to step over (which no policy can pass) and then
    counting all of them (which a climbing policy can).
    """
    boxes = []
    for obstacle in obstacles:
        centre = obstacle.get("center_xy", (0.0, 0.0))
        half_size = obstacle.get("half_size_xy", (0.0, 0.0))
        boxes.append(
            (
                float(centre[0]) - float(half_size[0]),  # type: ignore[index]
                float(centre[0]) + float(half_size[0]),  # type: ignore[index]
                float(centre[1]) - float(half_size[1]),  # type: ignore[index]
                float(centre[1]) + float(half_size[1]),  # type: ignore[index]
                float(obstacle.get("height_m", 0.0)),  # type: ignore[arg-type]
            )
        )
    edges = sorted({value for box in boxes for value in box[:2]})
    required_lane = 2.0 * body_radius_m
    worst = Solvability.PASSABLE_BYPASS
    clearance = 0.0
    narrowest = float(course_half_width_m * 2.0)
    severity = {
        Solvability.PASSABLE_BYPASS: 0,
        Solvability.REQUIRES_CLIMB: 1,
        Solvability.IMPASSABLE: 2,
    }
    for lower_edge, upper_edge in zip(edges[:-1], edges[1:]):
        station = 0.5 * (lower_edge + upper_edge)
        active = [box for box in boxes if box[0] < station < box[1]]
        if not active:
            continue
        lane_all = _widest_free_lane(
            [(box[2], box[3]) for box in active], course_half_width_m
        )
        narrowest = min(narrowest, lane_all)
        if lane_all >= required_lane:
            continue
        unjumpable = [box for box in active if box[4] > maximum_steppable_height_m]
        lane_hard = _widest_free_lane(
            [(box[2], box[3]) for box in unjumpable], course_half_width_m
        )
        if lane_hard < required_lane:
            verdict = Solvability.IMPASSABLE
            station_clearance = max(box[4] for box in unjumpable) if unjumpable else 0.0
        else:
            verdict = Solvability.REQUIRES_CLIMB
            steppable = [box for box in active if box[4] <= maximum_steppable_height_m]
            # The cheapest crossing is the lowest obstacle whose removal on its
            # own opens a lane; if no single crossing suffices, every one of them
            # has to be cleared, so the tallest sets the requirement.
            openers = [
                box[4]
                for box in steppable
                if _widest_free_lane(
                    [(other[2], other[3]) for other in active if other is not box],
                    course_half_width_m,
                )
                >= required_lane
            ]
            station_clearance = (
                min(openers) if openers
                else (max(box[4] for box in steppable) if steppable else 0.0)
            )
        if severity[verdict] > severity[worst]:
            worst = verdict
        clearance = max(clearance, station_clearance)
    return worst, clearance, narrowest


def assess_layout(
    layout: Mapping[str, object],
    *,
    body_radius_m: float,
    maximum_steppable_height_m: float = 0.16,
) -> LayoutSolvability:
    """Classify a whole layout by its most restrictive obstacle.

    The aggregate verdict is the worst individual verdict, because a route must
    get past every obstacle: one impassable bar makes the course impassable no
    matter how open the rest of it is.
    """
    course_half_width = float(layout.get("course_half_width_m", 0.0))  # type: ignore[arg-type]
    raw_obstacles: Sequence[Mapping[str, object]] = layout.get("obstacles", ())  # type: ignore[assignment]

    assessed = tuple(
        assess_obstacle(
            obstacle,
            course_half_width_m=course_half_width,
            body_radius_m=body_radius_m,
            maximum_steppable_height_m=maximum_steppable_height_m,
        )
        for obstacle in raw_obstacles
    )

    if not assessed:
        # An empty course is trivially passable, and saying so explicitly avoids a
        # spurious "impassable" verdict from an empty max().
        return LayoutSolvability(
            verdict=Solvability.PASSABLE_BYPASS,
            obstacles=(),
            maximum_required_clearance_m=0.0,
            narrowest_required_corridor_m=course_half_width * 2.0,
        )

    severity = {
        Solvability.PASSABLE_BYPASS: 0,
        Solvability.REQUIRES_CLIMB: 1,
        Solvability.IMPASSABLE: 2,
    }
    worst = max(assessed, key=lambda obstacle: severity[obstacle.verdict]).verdict

    climb_heights = [
        obstacle.height_m
        for obstacle in assessed
        if obstacle.verdict in (Solvability.REQUIRES_CLIMB, Solvability.IMPASSABLE)
    ]
    clearance = max(climb_heights) if climb_heights else 0.0
    corridor = min(obstacle.widest_free_corridor_m for obstacle in assessed)

    # Obstacles block jointly, not one at a time.  The per-obstacle pass above
    # cannot see a lane closed by two obstacles that each leave room on their own
    # side, so a longitudinal sweep escalates the verdict where that happens.  It
    # only ever escalates: a station sweep can reveal a blockage the per-obstacle
    # pass missed, never clear one it found.
    if course_half_width > 0.0:
        station_verdict, station_clearance, station_lane = _station_verdicts(
            raw_obstacles,
            course_half_width_m=course_half_width,
            body_radius_m=body_radius_m,
            maximum_steppable_height_m=maximum_steppable_height_m,
        )
        if severity[station_verdict] > severity[worst]:
            worst = station_verdict
        clearance = max(clearance, station_clearance)
        corridor = min(corridor, station_lane)

    return LayoutSolvability(
        verdict=worst,
        obstacles=assessed,
        maximum_required_clearance_m=clearance,
        narrowest_required_corridor_m=corridor,
    )


def required_foot_clearance_m(
    layout_solvability: LayoutSolvability,
    *,
    foot_radius_m: float = 0.02,
    safety_margin_m: float = 0.02,
) -> float:
    """Foot-centre height needed to clear this layout's tallest mandatory obstacle.

    Returns the height a foot's centre must reach, which is what a clearance reward
    measures. This is strictly greater than the obstacle height: the foot has a
    radius, and a foot grazing the top edge still collides.

    A swing-clearance reward target must exceed this number. A target below it
    saturates while the foot still strikes the obstacle, so the policy earns full
    credit for a gait that cannot pass.
    """
    if layout_solvability.maximum_required_clearance_m <= 0.0:
        return 0.0
    return (
        layout_solvability.maximum_required_clearance_m + foot_radius_m + safety_margin_m
    )


def audit_dose_series(
    layouts: Iterable[Mapping[str, object]],
    *,
    body_radius_m: float,
    maximum_steppable_height_m: float = 0.16,
) -> list[LayoutSolvability]:
    """Assess an ordered dose sweep, one verdict per dose."""
    return [
        assess_layout(
            layout,
            body_radius_m=body_radius_m,
            maximum_steppable_height_m=maximum_steppable_height_m,
        )
        for layout in layouts
    ]


def scorable_dose_indices(series: Sequence[LayoutSolvability]) -> tuple[int, ...]:
    """Indices of doses that may enter an architecture comparison.

    Impassable doses are excluded. They contribute a guaranteed zero for every
    architecture, so including them dilutes a real effect toward zero and inflates
    the apparent difficulty of the tier.
    """
    return tuple(
        index for index, entry in enumerate(series) if entry.verdict.is_scorable()
    )


def render_dose_audit(series: Sequence[LayoutSolvability]) -> str:
    """Format dose-series verdicts as a table for run logs and reports."""
    header = (
        f"{'dose':<6}{'verdict':<20}{'clearance_req_m':>16}{'corridor_m':>13}{'scorable':>10}"
    )
    rows = [header, "-" * len(header)]
    for index, entry in enumerate(series):
        rows.append(
            f"{index:<6}{entry.verdict.value:<20}"
            f"{entry.maximum_required_clearance_m:>16.3f}"
            f"{entry.narrowest_required_corridor_m:>13.3f}"
            f"{('yes' if entry.verdict.is_scorable() else 'NO'):>10}"
        )
    return "\n".join(rows)


__all__ = [
    "LayoutSolvability",
    "ObstacleClearanceRequirement",
    "Solvability",
    "assess_layout",
    "assess_obstacle",
    "audit_dose_series",
    "render_dose_audit",
    "required_foot_clearance_m",
    "scorable_dose_indices",
]
