"""Tests for the geometric solvability check.

The check separates "the policy cannot do this" from "no policy could do this".
These tests pin cases that are easy to misclassify: a full-width bar with no
bypass, a corridor that is wide in absolute terms but too narrow for the body,
and a clearance target set below the obstacle it is meant to clear.
"""

from __future__ import annotations

import pytest

from holo.course.solvability import (
    Solvability,
    assess_layout,
    assess_obstacle,
    audit_dose_series,
    render_dose_audit,
    required_foot_clearance_m,
    scorable_dose_indices,
)

BODY_RADIUS = 0.24  # Go2 leg-inclusive navigation radius
COURSE_HALF_WIDTH = 1.6


def _bar(height: float, half_extent_y: float, centre_y: float = 0.0) -> dict:
    return {
        "name": f"bar_{height}",
        "kind": "low_bar",
        "height_m": height,
        "center_xy": [1.0, centre_y],
        "half_size_xy": [0.12, half_extent_y],
    }


def test_full_width_bar_below_step_limit_requires_climb() -> None:
    """The real C4 case: bar spans wall to wall, so no bypass exists."""
    obstacle = assess_obstacle(
        _bar(0.14, COURSE_HALF_WIDTH),
        course_half_width_m=COURSE_HALF_WIDTH,
        body_radius_m=BODY_RADIUS,
        maximum_steppable_height_m=0.16,
    )
    assert obstacle.verdict is Solvability.REQUIRES_CLIMB
    assert obstacle.widest_free_corridor_m == pytest.approx(0.0)


def test_full_width_bar_above_step_limit_is_impassable() -> None:
    obstacle = assess_obstacle(
        _bar(0.40, COURSE_HALF_WIDTH),
        course_half_width_m=COURSE_HALF_WIDTH,
        body_radius_m=BODY_RADIUS,
        maximum_steppable_height_m=0.16,
    )
    assert obstacle.verdict is Solvability.IMPASSABLE
    assert not obstacle.verdict.is_scorable()


def test_corridor_must_fit_the_body_diameter_not_its_radius() -> None:
    """A 0.35 m gap does not admit a 0.24 m-radius body (needs 0.48 m)."""
    narrow = assess_obstacle(
        _bar(0.40, COURSE_HALF_WIDTH - 0.35),
        course_half_width_m=COURSE_HALF_WIDTH,
        body_radius_m=BODY_RADIUS,
        maximum_steppable_height_m=0.16,
    )
    assert narrow.widest_free_corridor_m == pytest.approx(0.35)
    assert narrow.verdict is Solvability.IMPASSABLE

    wide = assess_obstacle(
        _bar(0.40, COURSE_HALF_WIDTH - 0.55),
        course_half_width_m=COURSE_HALF_WIDTH,
        body_radius_m=BODY_RADIUS,
        maximum_steppable_height_m=0.16,
    )
    assert wide.widest_free_corridor_m == pytest.approx(0.55)
    assert wide.verdict is Solvability.PASSABLE_BYPASS


def test_layout_verdict_is_the_worst_obstacle() -> None:
    """A route must clear every obstacle, so one blocker blocks the course."""
    layout = {
        "course_half_width_m": COURSE_HALF_WIDTH,
        "obstacles": [
            _bar(0.10, 0.2, centre_y=1.0),          # easily bypassed
            _bar(0.40, COURSE_HALF_WIDTH),           # spans everything
        ],
    }
    assert assess_layout(layout, body_radius_m=BODY_RADIUS).verdict is Solvability.IMPASSABLE


def test_empty_course_is_passable() -> None:
    layout = {"course_half_width_m": COURSE_HALF_WIDTH, "obstacles": []}
    result = assess_layout(layout, body_radius_m=BODY_RADIUS)
    assert result.verdict is Solvability.PASSABLE_BYPASS
    assert result.maximum_required_clearance_m == 0.0


def test_required_clearance_exceeds_the_obstacle_height() -> None:
    """A foot grazing the top edge still collides, so the target must be higher."""
    layout = {
        "course_half_width_m": COURSE_HALF_WIDTH,
        "obstacles": [_bar(0.14, COURSE_HALF_WIDTH)],
    }
    required = required_foot_clearance_m(assess_layout(layout, body_radius_m=BODY_RADIUS))
    assert required > 0.14
    assert required == pytest.approx(0.18)


def test_required_clearance_is_zero_when_nothing_must_be_climbed() -> None:
    layout = {
        "course_half_width_m": COURSE_HALF_WIDTH,
        "obstacles": [_bar(0.40, 0.2, centre_y=1.2)],
    }
    assert required_foot_clearance_m(assess_layout(layout, body_radius_m=BODY_RADIUS)) == 0.0


def test_impassable_doses_are_excluded_from_scoring() -> None:
    """Scoring a guaranteed zero dilutes any real effect toward zero."""
    layouts = [
        {"course_half_width_m": COURSE_HALF_WIDTH, "obstacles": []},
        {"course_half_width_m": COURSE_HALF_WIDTH, "obstacles": [_bar(0.14, COURSE_HALF_WIDTH)]},
        {"course_half_width_m": COURSE_HALF_WIDTH, "obstacles": [_bar(0.40, COURSE_HALF_WIDTH)]},
    ]
    series = audit_dose_series(layouts, body_radius_m=BODY_RADIUS)
    assert [entry.verdict for entry in series] == [
        Solvability.PASSABLE_BYPASS,
        Solvability.REQUIRES_CLIMB,
        Solvability.IMPASSABLE,
    ]
    assert scorable_dose_indices(series) == (0, 1)


def test_audit_renders_a_table() -> None:
    layouts = [{"course_half_width_m": COURSE_HALF_WIDTH, "obstacles": [_bar(0.14, COURSE_HALF_WIDTH)]}]
    rendered = render_dose_audit(audit_dose_series(layouts, body_radius_m=BODY_RADIUS))
    assert "requires_climb" in rendered
    assert "clearance_req_m" in rendered


def _post(centre_y: float, half_extent_y: float, height: float = 1.0) -> dict:
    """One side of a C3 aperture gate, at the fixed C3 x station."""
    return {
        "name": f"gate_{centre_y}",
        "kind": "aperture_gate",
        "height_m": height,
        "center_xy": [1.5, centre_y],
        "half_size_xy": [0.12, half_extent_y],
    }


def test_two_posts_that_each_leave_a_corridor_can_still_close_the_lane() -> None:
    """The C3 gap=0.20 m gate geometry.

    Each post leaves a wide gap on its own side, so a per-obstacle check reports
    PASSABLE_BYPASS with a 0.85 m corridor. The only continuous lane is the
    0.20 m slot between them, and a 0.24 m-radius body needs 0.48 m; the A*
    route planner finds no route through it. Reporting this as bypassable would
    let an impossible dose be scored as an architecture null.
    """
    layout = {
        "course_half_width_m": 1.0,
        "obstacles": [_post(-0.675, 0.325), _post(0.425, 0.575)],
    }
    per_obstacle = [
        assess_obstacle(
            obstacle,
            course_half_width_m=1.0,
            body_radius_m=BODY_RADIUS,
            maximum_steppable_height_m=0.16,
        )
        for obstacle in layout["obstacles"]
    ]
    # Each post, judged alone, is bypassable.
    assert all(o.verdict is Solvability.PASSABLE_BYPASS for o in per_obstacle)

    result = assess_layout(layout, body_radius_m=BODY_RADIUS)
    assert result.verdict is Solvability.IMPASSABLE
    assert not result.verdict.is_scorable()
    assert result.narrowest_required_corridor_m == pytest.approx(0.20)


def test_a_lane_wider_than_the_body_is_still_bypassable() -> None:
    """Joint lane blocking must not turn every gate into a blockage."""
    layout = {
        "course_half_width_m": 1.0,
        "obstacles": [_post(-0.75, 0.25), _post(0.75, 0.25)],
    }
    result = assess_layout(layout, body_radius_m=BODY_RADIUS)
    assert result.verdict is Solvability.PASSABLE_BYPASS
    assert result.narrowest_required_corridor_m == pytest.approx(1.0)


def test_obstacles_at_different_stations_do_not_block_each_other() -> None:
    """Two staggered posts leave a weaving route; only same-station overlap blocks."""
    upstream = _post(-0.6, 0.4)
    downstream = dict(_post(0.6, 0.4), center_xy=[3.0, 0.6])
    layout = {"course_half_width_m": 1.0, "obstacles": [upstream, downstream]}
    assert (
        assess_layout(layout, body_radius_m=BODY_RADIUS).verdict
        is Solvability.PASSABLE_BYPASS
    )


def test_two_low_bars_that_jointly_close_the_lane_require_a_climb() -> None:
    """Joint blockage by steppable curbs is a climb, not an impassability."""
    layout = {
        "course_half_width_m": 1.0,
        "obstacles": [
            dict(_bar(0.08, 0.55, centre_y=-0.45), center_xy=[1.5, -0.45]),
            dict(_bar(0.14, 0.45, centre_y=0.55), center_xy=[1.5, 0.55]),
        ],
    }
    result = assess_layout(layout, body_radius_m=BODY_RADIUS)
    assert result.verdict is Solvability.REQUIRES_CLIMB
    # Crossing the lower of the two bars opens the lane, so that is the
    # requirement, not the taller bar the robot never has to touch.
    assert result.maximum_required_clearance_m == pytest.approx(0.08)
