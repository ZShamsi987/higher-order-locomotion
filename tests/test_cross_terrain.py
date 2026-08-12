"""Tests for the C5 cross-terrain design.

The failure this guards against is a floored matrix being reported as a null:
if every cell is geometrically impossible, the tier produces zeros for every
architecture and those zeros carry no information about any architecture.
"""

from __future__ import annotations

import pytest

from holo.course.cross_terrain import (
    CROSS_TERRAIN_PROFILES,
    TERRAIN_EFFECTIVE_RELIEF_M,
    build_cross_terrain_matrix,
    render_matrix,
    select_viable_doses,
    terrain_adjusted_layout,
)

BODY_RADIUS = 0.24
EMPTY = {"course_half_width_m": 1.6, "obstacles": []}
FULL_WIDTH_BAR = {
    "course_half_width_m": 1.6,
    "obstacles": [
        {
            "name": "low_bar",
            "kind": "low_bar",
            "height_m": 0.14,
            "center_xy": [1.92, 0.0],
            "half_size_xy": [0.12, 1.6],
        }
    ],
}


def test_matrix_is_five_by_five() -> None:
    matrix = build_cross_terrain_matrix(
        EMPTY, body_radius_m=BODY_RADIUS, achievable_foot_clearance_m=0.20
    )
    assert len(matrix.cells) == len(CROSS_TERRAIN_PROFILES) ** 2 == 25
    assert len(matrix.diagonal_cells) == 5


def test_terrain_relief_raises_effective_obstacle_height() -> None:
    """An obstacle on rough ground is a taller barrier than the same obstacle on a plane."""
    adjusted = terrain_adjusted_layout(FULL_WIDTH_BAR, "steps")
    assert adjusted["obstacles"][0]["height_m"] == pytest.approx(
        0.14 + TERRAIN_EFFECTIVE_RELIEF_M["steps"]
    )
    # The original must not be mutated; it is reused for every other terrain.
    assert FULL_WIDTH_BAR["obstacles"][0]["height_m"] == pytest.approx(0.14)


def test_flat_terrain_adds_no_relief() -> None:
    adjusted = terrain_adjusted_layout(FULL_WIDTH_BAR, "flat")
    assert adjusted["obstacles"][0]["height_m"] == pytest.approx(0.14)


def test_unknown_terrain_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown terrain"):
        terrain_adjusted_layout(FULL_WIDTH_BAR, "lava")


def test_obstacle_free_dose_is_fully_scorable_on_every_terrain() -> None:
    matrix = build_cross_terrain_matrix(
        EMPTY, body_radius_m=BODY_RADIUS, achievable_foot_clearance_m=0.20
    )
    assert len(matrix.scorable_cells) == 25
    assert matrix.is_estimable()


def test_insufficient_clearance_floors_the_entire_matrix() -> None:
    """A 0.12 m clearance capability leaves no scorable cell."""
    matrix = build_cross_terrain_matrix(
        FULL_WIDTH_BAR, body_radius_m=BODY_RADIUS, achievable_foot_clearance_m=0.12
    )
    assert len(matrix.scorable_cells) == 0
    assert not matrix.is_estimable()
    # Two distinct causes coexist: the low-relief terrains fail on clearance,
    # while the rough ones exceed the steppable-height limit outright. Both are
    # reported, because they call for different remedies: a better policy for
    # the first, a lower bar for the second.
    #
    # ``sand`` falls under the steppable cause: its 0.045 m relief puts a 0.14 m
    # bar at 0.185 m, above the 0.16 m steppable limit.
    reasons = {cell.target_terrain: cell.exclusion_reason for cell in matrix.excluded_cells}
    assert "clearance" in reasons["flat"]
    assert "steppable limit" in reasons["sand"]
    assert "steppable limit" in reasons["steps"]


def test_sufficient_clearance_recovers_only_the_zero_relief_terrain() -> None:
    """At the real terrain reliefs, a 0.14 m bar survives on flat ground alone.

    Sand relief is 0.045 m, so the bar stands 0.185 m on sand, past the
    steppable limit, and no amount of foot clearance recovers it.
    """
    matrix = build_cross_terrain_matrix(
        FULL_WIDTH_BAR, body_radius_m=BODY_RADIUS, achievable_foot_clearance_m=0.20
    )
    assert matrix.is_estimable()
    scorable_targets = {cell.target_terrain for cell in matrix.scorable_cells}
    assert scorable_targets == {"flat"}


def test_rough_terrain_is_blocked_by_the_steppable_limit_not_by_clearance() -> None:
    """Raising clearance cannot rescue a bar that exceeds the steppable height."""
    modest = build_cross_terrain_matrix(
        FULL_WIDTH_BAR, body_radius_m=BODY_RADIUS, achievable_foot_clearance_m=0.20
    )
    generous = build_cross_terrain_matrix(
        FULL_WIDTH_BAR, body_radius_m=BODY_RADIUS, achievable_foot_clearance_m=0.50
    )
    assert len(modest.scorable_cells) == len(generous.scorable_cells)
    rough = [
        cell for cell in generous.excluded_cells if cell.target_terrain == "steps"
    ]
    assert rough and all("steppable limit" in cell.exclusion_reason for cell in rough)


def test_estimability_requires_both_a_diagonal_and_an_off_diagonal_cell() -> None:
    matrix = build_cross_terrain_matrix(
        FULL_WIDTH_BAR, body_radius_m=BODY_RADIUS, achievable_foot_clearance_m=0.20
    )
    assert matrix.diagonal_cells and matrix.off_diagonal_cells
    assert matrix.is_estimable()


def test_dose_selection_keeps_only_estimable_doses() -> None:
    impossible = {
        "course_half_width_m": 1.6,
        "obstacles": [
            {
                "name": "wall",
                "kind": "tall_block",
                "height_m": 0.45,
                "center_xy": [2.0, 0.0],
                "half_size_xy": [0.12, 1.6],
            }
        ],
    }
    viable = select_viable_doses(
        [EMPTY, FULL_WIDTH_BAR, impossible],
        body_radius_m=BODY_RADIUS,
        achievable_foot_clearance_m=0.20,
    )
    assert viable == [0, 1]


def test_matrix_renders_with_exclusion_marks() -> None:
    rendered = render_matrix(
        build_cross_terrain_matrix(
            FULL_WIDTH_BAR, body_radius_m=BODY_RADIUS, achievable_foot_clearance_m=0.20
        )
    )
    assert "D = in-terrain control" in rendered
    assert "x" in rendered


def test_effective_relief_matches_the_generated_heightfields() -> None:
    """The C5 screen must use the relief the terrain generator actually produces.

    ``procedural_heightfield`` normalises each profile to exactly [0, 1] before
    ``applied_terrain`` multiplies by ``maximum_relief_m``, so the realised
    worst-case relief is that constant. Understating it would admit cells whose
    obstacle cannot be cleared on the target terrain and fabricate a null.
    """
    from holo.sim.terrain import TERRAIN_PROFILES

    from holo.course.cross_terrain import (
        CROSS_TERRAIN_PROFILES,
        TERRAIN_EFFECTIVE_RELIEF_M,
    )

    for name in CROSS_TERRAIN_PROFILES:
        assert TERRAIN_EFFECTIVE_RELIEF_M[name] == pytest.approx(
            TERRAIN_PROFILES[name].maximum_relief_m
        ), f"C5 relief for {name!r} disagrees with the terrain generator"


def test_generated_heightfields_attain_their_declared_relief() -> None:
    """Guards the premise of the constant above: the profile span is fully used."""
    import numpy as np

    from holo.sim.terrain import TERRAIN_PROFILES, procedural_heightfield

    from holo.course.cross_terrain import CROSS_TERRAIN_PROFILES

    for name in CROSS_TERRAIN_PROFILES:
        if not TERRAIN_PROFILES[name].uses_heightfield:
            continue
        samples = procedural_heightfield(name, seed=0)
        assert float(np.max(samples)) == pytest.approx(1.0, abs=1e-6)
        assert float(np.min(samples)) == pytest.approx(0.0, abs=1e-6)
