"""Challenge metrics and the obstacle-course failure taxonomy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

import numpy as np

from holo.course.layouts import ChallengeLayout, Waypoint


class FailureClass(str, Enum):
    FRONT_LEG_STALL = "front_leg_stall"
    HIND_LEG_SNAG = "hind_leg_snag"
    TOPPLE_FORWARD = "topple_forward"
    TOPPLE_SIDEWAYS = "topple_sideways"
    STALL_WITHOUT_CONTACT = "stall_without_contact"
    WALL_OR_OBSTACLE_DEPARTURE = "wall_or_obstacle_departure"
    NUMERICAL_DIVERGENCE = "numerical_divergence"
    DID_NOT_REACH = "did_not_reach"
    MOTION_QUALITY_REJECTED = "motion_quality_rejected"
    APERTURE_NOT_CLEARED = "aperture_not_cleared"
    HEADING_NOT_ACHIEVED = "heading_not_achieved"
    BACKTRACKED = "backtracked"
    SUCCESS = "success"


# How far a robot may retreat behind a waypoint it has already been credited
# with before the traverse stops counting as forward course progression.
#
# Waypoint credit is monotone: once ``reached_count`` increments it is never
# revoked, and ``progress_ratio`` is a high-water mark. Without a committed
# plane a "bank and reverse" exploit is free: collect a waypoint, then back up
# as far as needed to line the body up for a narrow gate, and no metric records
# it. ``aperture_audit`` already forbids banking a gate crossing and reusing it;
# this is the equivalent rule for waypoints.
#
# The tolerance is twice the default 0.25 m capture radius. A robot that
# captures at the near edge of the disc, overshoots, and settles stays within
# 0.25 m, so 0.50 m admits ordinary settling and stumble recovery while still
# rejecting a repositioning manoeuvre. ``max_reverse_progress_m`` is reported
# for every rollout so the threshold can be checked against real data.
BACKTRACK_TOLERANCE_M = 0.50


@dataclass(frozen=True)
class GauntletMetrics:
    progress_ratio: float
    path_efficiency: float | None
    completion_time_s: float | None
    collision_count: int
    failure: FailureClass


@dataclass(frozen=True)
class ApertureAudit:
    required: int
    cleared_forward: int
    all_cleared_forward: bool
    minimum_body_clearance_m: float | None


@dataclass(frozen=True)
class ReverseProgressAudit:
    """How far a rollout retreated behind waypoints it had already banked."""

    max_reverse_progress_m: float
    committed_waypoint: int | None
    backtracked: bool
    tolerance_m: float


def _route_arc_lengths(
    nodes: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Arc-length position of each point projected onto a route polyline.

    Args:
        nodes: ``[n, 2]`` polyline vertices, in order (start, then waypoints).
        points: ``[t, 2]`` positions to locate along it.

    Returns:
        ``(node_s, point_s)``: the cumulative arc length in metres of every
        node, and of each point's closest point on the polyline. Distance is
        measured to the whole polyline, so a position beside the route locates
        at the arc length of the nearest segment rather than being extrapolated.
    """
    segments = nodes[1:] - nodes[:-1]
    lengths = np.linalg.norm(segments, axis=1)
    node_s = np.concatenate(([0.0], np.cumsum(lengths)))
    safe = np.maximum(lengths, 1e-12)
    # Clamped projection of every point onto every segment: [t, segments].
    relative = points[:, None, :] - nodes[None, :-1, :]
    fraction = np.clip(
        np.einsum("tsc,sc->ts", relative, segments) / (safe**2)[None, :], 0.0, 1.0
    )
    closest = nodes[None, :-1, :] + fraction[:, :, None] * segments[None, :, :]
    distance = np.linalg.norm(points[:, None, :] - closest, axis=2)
    pick = np.argmin(distance, axis=1)
    rows = np.arange(points.shape[0])
    point_s = node_s[pick] + fraction[rows, pick] * lengths[pick]
    return node_s, point_s


def reverse_progress_audit(
    layout: ChallengeLayout,
    realised_path_xy: Sequence[Sequence[float]],
    waypoints_reached_per_step: Sequence[int],
    *,
    tolerance_m: float = BACKTRACK_TOLERANCE_M,
) -> ReverseProgressAudit:
    """Measure retreat behind each committed waypoint, in metres.

    Once waypoint ``k`` is credited the rollout must not return to course it has
    already covered. Retreat is the larger of two measures, because neither
    alone is sufficient:

    1. Route arc length. How far the position, projected onto the route
       polyline, falls behind waypoint ``k``. This is direction-agnostic and
       catches a retreat straight back down the leg the robot arrived on.
    2. Outgoing progress plane. How far the position sits behind a plane at
       waypoint ``k`` whose normal points toward waypoint ``k + 1``. This
       catches a retreat directly away from the next target even when it leaves
       the route corridor sideways, where the arc-length measure under-reads.

    Measure 2 alone has a blind spot. Its normal is the outgoing leg, so a
    retreat back along the incoming leg is only seen through
    ``cos(turn angle)``. C4 turns 77-80 degrees at every interior waypoint, so
    a 2.0 m retreat would register as only 0.36-0.46 m. Taking the maximum of
    the two measures covers that case without weakening measure 2.

    The final waypoint has no outgoing leg, so measure 2 falls back to its
    incoming direction.

    Args:
        layout: the course layout. Supplies waypoints and the start anchor.
        realised_path_xy: ``[time, 2]`` trunk positions in the world frame, in
            metres.
        waypoints_reached_per_step: ``[time]`` monotone count of waypoints
            credited at each sample, as recorded by the rollout.
        tolerance_m: retreat allowed before the traverse is called backtracked.

    Returns:
        The largest retreat in metres, which waypoint it was measured behind,
        and whether it exceeded ``tolerance_m``. A non-finite path returns a
        backtracked verdict rather than a silent zero, so numerical divergence
        can never look like a clean traverse.
    """
    if not math.isfinite(float(tolerance_m)) or float(tolerance_m) < 0.0:
        raise ValueError("backtrack tolerance must be finite and non-negative")
    path = np.asarray(realised_path_xy, dtype=float)
    reached = np.asarray(waypoints_reached_per_step, dtype=int)
    if path.ndim != 2 or path.shape[1] != 2 or path.shape[0] < 1:
        raise ValueError("reverse-progress audit requires a non-empty [time, 2] path")
    if reached.shape != (path.shape[0],):
        raise ValueError(
            "waypoints_reached_per_step must supply one count per path sample"
        )
    if not np.isfinite(path).all():
        return ReverseProgressAudit(math.inf, None, True, float(tolerance_m))

    waypoints = [(float(w.x_m), float(w.y_m)) for w in layout.waypoints]
    anchors = [tuple(float(v) for v in layout.start_xy), *waypoints[:-1]]

    def outgoing_direction(index: int) -> np.ndarray:
        origin = np.asarray(waypoints[index], dtype=float)
        following = (
            np.asarray(waypoints[index + 1], dtype=float)
            if index + 1 < len(waypoints)
            else origin
        )
        vector = following - origin
        if float(np.linalg.norm(vector)) <= 1e-9:
            vector = origin - np.asarray(anchors[index], dtype=float)
        return vector / max(float(np.linalg.norm(vector)), 1e-9)

    # Route polyline: the start anchor followed by every waypoint in order.  Its
    # node ``index + 1`` is waypoint ``index``.
    nodes = np.asarray([anchors[0], *waypoints], dtype=float)
    node_s, point_s = _route_arc_lengths(nodes, path)

    worst = 0.0
    worst_waypoint: int | None = None
    for index in range(len(waypoints)):
        # Samples where this waypoint is the most recent credited one.
        live = reached == index + 1
        if not live.any():
            continue
        origin = np.asarray(waypoints[index], dtype=float)
        signed = (path[live] - origin) @ outgoing_direction(index)
        plane_retreat = max(0.0, -float(signed.min()))
        arc_retreat = max(0.0, float(node_s[index + 1] - point_s[live].min()))
        retreat = max(plane_retreat, arc_retreat)
        if retreat > worst:
            worst, worst_waypoint = retreat, index
    return ReverseProgressAudit(
        max_reverse_progress_m=worst,
        committed_waypoint=worst_waypoint,
        backtracked=worst > float(tolerance_m),
        tolerance_m=float(tolerance_m),
    )


# Minimum per-step displacement along the incoming leg for a capture to count.
#
# Shared with the JAX rollout in ``scripts/train.py``, which cannot call this
# NumPy function inside a ``jax.lax.scan`` and so re-expresses the same
# predicate on traced arrays. Keeping the constant here stops the two
# implementations from drifting apart numerically.
MINIMUM_FORWARD_CAPTURE_STEP_M = 1e-5


def waypoint_capture_is_valid(
    *,
    position_xy: Sequence[float],
    previous_position_xy: Sequence[float],
    incoming_anchor_xy: Sequence[float],
    waypoint: Waypoint,
    minimum_forward_step_m: float = MINIMUM_FORWARD_CAPTURE_STEP_M,
) -> bool:
    """Accept a waypoint only while entering it along the declared route.

    Distance alone lets a robot overshoot a target and collect it while moving
    backward. Requiring positive progress on the incoming segment makes the
    waypoint sequence directional without rewarding speed or path style.

    This is the reference definition of a capture. The rollout loop in
    ``scripts/train.py`` re-expresses it in JAX; both must agree.
    """
    position = np.asarray(position_xy, dtype=float)
    previous = np.asarray(previous_position_xy, dtype=float)
    anchor = np.asarray(incoming_anchor_xy, dtype=float)
    target = np.asarray((waypoint.x_m, waypoint.y_m), dtype=float)
    if any(value.shape != (2,) for value in (position, previous, anchor, target)):
        raise ValueError("waypoint capture coordinates must be 2-D")
    if not np.isfinite(np.concatenate((position, previous, anchor, target))).all():
        return False
    incoming = target - anchor
    length = float(np.linalg.norm(incoming))
    if length <= 1e-9:
        raise ValueError("a waypoint cannot coincide with its incoming anchor")
    direction = incoming / length
    forward_step = float(np.dot(position - previous, direction))
    return bool(
        np.linalg.norm(position - target) <= waypoint.capture_radius_m
        and forward_step >= minimum_forward_step_m
    )


def aperture_audit(
    layout: ChallengeLayout,
    realised_path_xy: Sequence[Sequence[float]],
    *,
    body_radius_m: float,
) -> ApertureAudit:
    """Verify that every C4/C5 gate was cleared forward and in course order.

    Args:
        layout: the course layout. Only ``aperture_gate`` obstacles are checked.
        realised_path_xy: ``[time, 2]`` trunk positions, world frame, metres.
        body_radius_m: half-width the body must fit inside the opening. This is
            ``RobotDescription.navigation_body_radius_m`` and is intended to be
            leg-inclusive, not the trunk half-width.

    What this does verify: each station is crossed left-to-right in increasing
    x, with the inflated body inside the physical opening, and stations are
    accepted in course order: a later gate crossed early cannot be banked and
    reused after backtracking (``first_allowed_segment``).

    What it does not verify, and the compensating check:

    - It models the robot as a disc about the trunk and never sees the legs,
      so a crossing where the trunk fits but a foot catches the gate post is
      still counted. ``rollout_challenge_collision_count`` comes from real MuJoCo
      contacts and is the independent signal for that case; the two are reported
      side by side and a clearance should not be read without it.
    - Crossings are detected by linear interpolation between consecutive samples.
      At the 50 Hz control rate and the 0.4 m/s commanded speed, samples are
      ~0.008 m apart against a gate depth of 0.26 m, so tunnelling between
      samples is not physically reachable here. That margin is a property of the
      current contract, not a guarantee; a faster command or a coarser sample
      rate would need a swept-volume test instead.
    """
    if body_radius_m <= 0.0:
        raise ValueError("body radius must be positive")
    grouped: dict[str, list[object]] = {}
    for obstacle in layout.obstacles:
        if obstacle.kind != "aperture_gate":
            continue
        station = obstacle.name.rsplit("_", 1)[0]
        grouped.setdefault(station, []).append(obstacle)
    if not grouped:
        return ApertureAudit(0, 0, True, None)

    path = np.asarray(realised_path_xy, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or path.shape[0] < 1:
        raise ValueError("aperture audit requires a non-empty [time, 2] path")
    if not np.isfinite(path).all():
        return ApertureAudit(len(grouped), 0, False, None)

    cleared = 0
    clearances: list[float] = []
    # A later gate crossed before an earlier one cannot be banked and reused
    # after backtracking. Each accepted crossing must occur after the preceding
    # station's accepted crossing in the sampled trajectory.
    first_allowed_segment = 0
    for station, boxes in sorted(
        grouped.items(), key=lambda item: float(np.mean([box.center_xy[0] for box in item[1]]))
    ):
        if len(boxes) != 2:
            raise ValueError(f"aperture station {station!r} must contain exactly two sides")
        lower, upper = sorted(boxes, key=lambda box: box.center_xy[1])
        station_x = float((lower.center_xy[0] + upper.center_xy[0]) / 2.0)
        opening_lower = float(lower.bounds[3])
        opening_upper = float(upper.bounds[2])
        if opening_upper <= opening_lower:
            raise ValueError(f"aperture station {station!r} has no opening")
        station_cleared = False
        best_clearance = -math.inf
        accepted_segment: int | None = None
        for segment, (before, after) in enumerate(
            zip(path[:-1], path[1:]), start=0
        ):
            if segment < first_allowed_segment:
                continue
            delta_x = float(after[0] - before[0])
            if delta_x <= 0.0 or not (before[0] < station_x <= after[0]):
                continue
            fraction = (station_x - float(before[0])) / delta_x
            crossing_y = float(before[1] + fraction * (after[1] - before[1]))
            clearance = min(
                crossing_y - opening_lower - body_radius_m,
                opening_upper - crossing_y - body_radius_m,
            )
            best_clearance = max(best_clearance, clearance)
            if clearance >= 0.0:
                station_cleared = True
                accepted_segment = segment
                break
        if station_cleared:
            cleared += 1
            first_allowed_segment = int(accepted_segment) + 1
        clearances.append(best_clearance)
    minimum = min(clearances) if clearances and all(math.isfinite(x) for x in clearances) else None
    return ApertureAudit(
        required=len(grouped),
        cleared_forward=cleared,
        all_cleared_forward=cleared == len(grouped),
        minimum_body_clearance_m=minimum,
    )


def path_length(points_xy: Sequence[Sequence[float]]) -> float:
    points = np.asarray(points_xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 1:
        raise ValueError("path must contain one or more 2-D points")
    if not np.isfinite(points).all():
        return math.inf
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def aligned_post_step_trace(
    initial_position_xy: Sequence[float],
    post_step_positions_xy: Sequence[Sequence[float]],
    post_step_waypoints_reached: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Align a reset sample with post-step positions and waypoint counts.

    The reset sample is time zero and has no captured waypoints. Every later
    position and count describes the state after the corresponding control
    step. Keeping that convention in one helper prevents path length, capture,
    and backtracking from silently using different time indices.
    """
    initial = np.asarray(initial_position_xy, dtype=float)
    positions = np.asarray(post_step_positions_xy, dtype=float)
    reached = np.asarray(post_step_waypoints_reached, dtype=int)
    if initial.shape != (2,):
        raise ValueError("initial rollout position must be 2-D")
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("post-step rollout positions must have shape [time, 2]")
    if reached.shape != (positions.shape[0],):
        raise ValueError("post-step waypoint counts must align with positions")
    return (
        np.concatenate((initial[None, :], positions), axis=0),
        np.concatenate((np.asarray([0], dtype=int), reached), axis=0),
    )


def completion_time_from_post_step_trace(
    post_step_waypoints_reached: Sequence[int],
    waypoint_count: int,
    control_dt_s: float,
) -> float | None:
    """Return exact elapsed time of the first post-step completion sample."""
    reached = np.asarray(post_step_waypoints_reached, dtype=int)
    if reached.ndim != 1 or waypoint_count <= 0:
        raise ValueError("completion trace and waypoint count are invalid")
    if not math.isfinite(float(control_dt_s)) or control_dt_s <= 0.0:
        raise ValueError("control dt must be finite and positive")
    completed = np.flatnonzero(reached >= waypoint_count)
    return float((completed[0] + 1) * control_dt_s) if completed.size else None


def terminal_segment_heading(layout: ChallengeLayout) -> float:
    """World-frame heading of the incoming segment at the final waypoint."""
    if not layout.waypoints:
        raise ValueError("terminal heading requires at least one waypoint")
    final = layout.waypoints[-1]
    anchor = (
        (layout.waypoints[-2].x_m, layout.waypoints[-2].y_m)
        if len(layout.waypoints) > 1
        else layout.start_xy
    )
    delta_x = float(final.x_m - anchor[0])
    delta_y = float(final.y_m - anchor[1])
    if math.hypot(delta_x, delta_y) <= 1e-9:
        raise ValueError("final waypoint must differ from its incoming anchor")
    return float(math.atan2(delta_y, delta_x))


def gauntlet_metrics(
    *,
    waypoints_reached: int,
    waypoint_count: int,
    realised_path_xy: Sequence[Sequence[float]],
    shortest_feasible_path_m: float,
    elapsed_s: float,
    collision_count: int,
    failure: FailureClass,
) -> GauntletMetrics:
    if waypoint_count <= 0 or not 0 <= waypoints_reached <= waypoint_count:
        raise ValueError("invalid waypoint progress")
    if (
        not math.isfinite(float(shortest_feasible_path_m))
        or shortest_feasible_path_m <= 0.0
        or not math.isfinite(float(elapsed_s))
        or elapsed_s < 0.0
        or collision_count < 0
    ):
        raise ValueError("gauntlet distances, time, and collision count are invalid")
    reached_all = waypoints_reached == waypoint_count
    if failure is FailureClass.SUCCESS and not reached_all:
        raise ValueError("success failure-class requires every waypoint")
    travelled = path_length(realised_path_xy)
    complete = reached_all and failure is FailureClass.SUCCESS
    efficiency = None
    if complete and math.isfinite(travelled):
        # Travelled / shortest feasible; the optimum is one, lower is better.
        #
        # Only defined for a completed traverse. For a failed rollout the ratio
        # would look excellent (a policy that walked 0.2 m of a 9 m course would
        # score 0.02), and any mean over the column would mix "efficient" with
        # "never started". ``None`` matches how ``completion_time_s`` behaves.
        efficiency = travelled / shortest_feasible_path_m
    return GauntletMetrics(
        progress_ratio=waypoints_reached / waypoint_count,
        path_efficiency=efficiency,
        completion_time_s=float(elapsed_s) if complete else None,
        collision_count=int(collision_count),
        failure=failure,
    )


def signed_heading_error(target_rad: float, achieved_rad: float) -> float:
    return float(math.atan2(math.sin(achieved_rad - target_rad), math.cos(achieved_rad - target_rad)))


__all__ = [
    "BACKTRACK_TOLERANCE_M",
    "MINIMUM_FORWARD_CAPTURE_STEP_M",
    "ApertureAudit",
    "FailureClass",
    "GauntletMetrics",
    "ReverseProgressAudit",
    "aligned_post_step_trace",
    "aperture_audit",
    "completion_time_from_post_step_trace",
    "gauntlet_metrics",
    "path_length",
    "reverse_progress_audit",
    "signed_heading_error",
    "terminal_segment_heading",
    "waypoint_capture_is_valid",
]
