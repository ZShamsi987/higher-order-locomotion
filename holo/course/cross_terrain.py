"""C5 cross-terrain design: the source x target transfer matrix.

C5 asks whether a structural advantage measured on one terrain survives being
moved to a different one. It reuses the C4 gauntlet layouts, re-grounded on each
of the five procedural terrain profiles, and evaluates every
``source_terrain -> target_terrain`` pair.

Design
------
Five terrains give a 5x5 matrix of 25 cells::

               target
             flat sand rocks hills steps
    flat      D    o     o     o     o
    sand      o    D     o     o     o
   source ... etc.

The five diagonal cells are in-terrain controls: a policy evaluated on the
terrain it trained on. The twenty off-diagonal cells are the transfer
measurements. The contrast of interest is off-diagonal versus diagonal, per
architecture, so the analysis uses a few aggregate contrasts rather than 400
cell-wise tests. At ten seeds a 400-test family could never reach significance.

Why this module refuses to score some cells
-------------------------------------------
C5 inherits C4's geometry, and most C4 doses contain a bar spanning the full
course width. On flat ground that bar demands a specific foot clearance; on
uneven terrain the effective clearance changes, because the ground under the bar
is no longer at zero height. A dose that is merely hard on flat ground can become
geometrically impossible on rough terrain, and scoring it would fabricate a null.

Every cell is therefore screened by :mod:`holo.course.solvability` against the
terrain-adjusted obstacle height before it enters the matrix. Cells that fail are
excluded, counted, and reported, never silently scored as zeros. The
double-bracket check in :mod:`holo.course.statistics` applies the same rule to
dose ranges, so a floored tier is not mistaken for a negative result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from holo.course.solvability import (
    LayoutSolvability,
    Solvability,
    assess_layout,
    required_foot_clearance_m,
)

# The five procedural terrain bases. `mixed` is excluded: it would add a sixth
# source arm, and the contrast family is fixed in advance at five bases.
CROSS_TERRAIN_PROFILES: tuple[str, ...] = ("flat", "sand", "rocks", "hills", "steps")

# Worst-case upward relief each profile can put under an obstacle, in metres.
# An obstacle sitting on a bump is effectively taller by this amount from the
# perspective of a foot that must clear it.
#
# These are not free parameters. ``procedural_heightfield`` normalises every
# profile's samples to exactly [0, 1] and ``applied_terrain`` scales them by that
# profile's ``maximum_relief_m``, so the realised relief attains the profile
# constant. Each value below must therefore equal
# ``holo.sim.terrain.TERRAIN_PROFILES[name].maximum_relief_m``; the literals are
# duplicated only to keep this module free of the MuJoCo import that
# ``holo.sim.terrain`` carries, and
# ``tests/test_cross_terrain.py::test_effective_relief_matches_the_generated_heightfields``
# fails if the two drift. Understating the relief would admit C5 cells whose
# obstacle cannot be cleared on the target terrain.
TERRAIN_EFFECTIVE_RELIEF_M: dict[str, float] = {
    "flat": 0.0,
    "sand": 0.045,
    "rocks": 0.13,
    "hills": 0.18,
    "steps": 0.15,
}


@dataclass(frozen=True)
class CrossTerrainCell:
    """One ``source -> target`` evaluation cell."""

    source_terrain: str
    target_terrain: str
    is_diagonal: bool
    solvability: LayoutSolvability
    required_clearance_m: float
    scorable: bool
    exclusion_reason: str | None = None

    def label(self) -> str:
        return f"{self.source_terrain}->{self.target_terrain}"


@dataclass(frozen=True)
class CrossTerrainMatrix:
    """The full 5x5 design, with unscorable cells identified."""

    cells: tuple[CrossTerrainCell, ...]
    profiles: tuple[str, ...]

    @property
    def scorable_cells(self) -> tuple[CrossTerrainCell, ...]:
        return tuple(cell for cell in self.cells if cell.scorable)

    @property
    def excluded_cells(self) -> tuple[CrossTerrainCell, ...]:
        return tuple(cell for cell in self.cells if not cell.scorable)

    @property
    def diagonal_cells(self) -> tuple[CrossTerrainCell, ...]:
        return tuple(cell for cell in self.scorable_cells if cell.is_diagonal)

    @property
    def off_diagonal_cells(self) -> tuple[CrossTerrainCell, ...]:
        return tuple(cell for cell in self.scorable_cells if not cell.is_diagonal)

    def is_estimable(self) -> bool:
        """Whether the matrix can support the off-diagonal-vs-diagonal contrast.

        Requires at least one scorable cell on each side. A matrix with an empty
        diagonal has no in-terrain control to compare against, so any transfer
        number from it is uninterpretable.
        """
        return bool(self.diagonal_cells) and bool(self.off_diagonal_cells)

    def summary(self) -> str:
        lines = [
            f"C5 matrix: {len(self.scorable_cells)}/{len(self.cells)} cells scorable "
            f"({len(self.diagonal_cells)} diagonal, {len(self.off_diagonal_cells)} off-diagonal)",
            f"estimable: {'yes' if self.is_estimable() else 'NO'}",
        ]
        if self.excluded_cells:
            lines.append("excluded:")
            lines.extend(
                f"  {cell.label()}: {cell.exclusion_reason}" for cell in self.excluded_cells
            )
        return "\n".join(lines)


def terrain_adjusted_layout(
    layout: Mapping[str, object], terrain: str
) -> dict[str, object]:
    """Return the layout with obstacle heights raised by the terrain's relief.

    An obstacle standing on rough ground presents a larger effective barrier than
    the same obstacle on a plane, because the foot must clear both the relief and
    the obstacle. Ignoring this makes a dose look passable on paper but floor in
    simulation.
    """
    if terrain not in TERRAIN_EFFECTIVE_RELIEF_M:
        raise ValueError(
            f"unknown terrain {terrain!r}; expected one of {sorted(TERRAIN_EFFECTIVE_RELIEF_M)}"
        )
    relief = TERRAIN_EFFECTIVE_RELIEF_M[terrain]
    adjusted = dict(layout)
    adjusted["obstacles"] = [
        {**obstacle, "height_m": float(obstacle.get("height_m", 0.0)) + relief}
        for obstacle in layout.get("obstacles", ())  # type: ignore[union-attr]
    ]
    return adjusted


def build_cross_terrain_matrix(
    layout: Mapping[str, object],
    *,
    body_radius_m: float,
    achievable_foot_clearance_m: float,
    maximum_steppable_height_m: float = 0.16,
    profiles: Sequence[str] = CROSS_TERRAIN_PROFILES,
) -> CrossTerrainMatrix:
    """Construct the 5x5 design, screening each cell for geometric solvability.

    Parameters
    ----------
    achievable_foot_clearance_m:
        The clearance the policy can actually produce, measured rather than assumed.
        A cell requiring more than this is excluded, because it would score zero
        for every architecture and contribute no information to the contrast.

    Notes
    -----
    Screening uses the target terrain, since that is where evaluation happens.
    The source terrain determines only which checkpoint is loaded.
    """
    cells: list[CrossTerrainCell] = []
    for source in profiles:
        for target in profiles:
            adjusted = terrain_adjusted_layout(layout, target)
            solvability = assess_layout(
                adjusted,
                body_radius_m=body_radius_m,
                maximum_steppable_height_m=maximum_steppable_height_m,
            )
            required = required_foot_clearance_m(solvability)

            scorable = True
            reason: str | None = None
            if solvability.verdict is Solvability.IMPASSABLE:
                scorable = False
                reason = (
                    f"obstacle spans the course above the {maximum_steppable_height_m:.2f} m "
                    "steppable limit on this terrain"
                )
            elif required > achievable_foot_clearance_m:
                scorable = False
                reason = (
                    f"requires {required:.3f} m foot clearance; measured capability is "
                    f"{achievable_foot_clearance_m:.3f} m"
                )

            cells.append(
                CrossTerrainCell(
                    source_terrain=source,
                    target_terrain=target,
                    is_diagonal=source == target,
                    solvability=solvability,
                    required_clearance_m=required,
                    scorable=scorable,
                    exclusion_reason=reason,
                )
            )
    return CrossTerrainMatrix(cells=tuple(cells), profiles=tuple(profiles))


def select_viable_doses(
    layouts: Iterable[Mapping[str, object]],
    *,
    body_radius_m: float,
    achievable_foot_clearance_m: float,
    profiles: Sequence[str] = CROSS_TERRAIN_PROFILES,
) -> list[int]:
    """Return indices of C4 doses whose C5 matrix would be estimable.

    Use this when planning a C5 evaluation: instead of running all doses across
    all terrains and finding afterwards that most cells floored, it identifies in
    advance which doses can yield a usable off-diagonal-versus-diagonal contrast.

    Running only these doses is not cherry-picking, provided the selection rule
    is fixed before the evaluation and reported with the result. It is the same
    logic as excluding a dose range that fails the double-bracket check. The
    selection depends only on geometry and a measured clearance capability, never
    on any architecture's score.
    """
    viable: list[int] = []
    for index, layout in enumerate(layouts):
        matrix = build_cross_terrain_matrix(
            layout,
            body_radius_m=body_radius_m,
            achievable_foot_clearance_m=achievable_foot_clearance_m,
            profiles=profiles,
        )
        if matrix.is_estimable():
            viable.append(index)
    return viable


def render_matrix(matrix: CrossTerrainMatrix) -> str:
    """Render the design as a grid, marking excluded cells."""
    profiles = matrix.profiles
    lookup = {(cell.source_terrain, cell.target_terrain): cell for cell in matrix.cells}
    header = f"{'source\\target':<16}" + "".join(f"{name:>8}" for name in profiles)
    rows = [header, "-" * len(header)]
    for source in profiles:
        cells = []
        for target in profiles:
            cell = lookup[(source, target)]
            if not cell.scorable:
                mark = "  x"
            elif cell.is_diagonal:
                mark = "  D"
            else:
                mark = "  o"
            cells.append(f"{mark:>8}")
        rows.append(f"{source:<16}" + "".join(cells))
    rows.append("")
    rows.append("D = in-terrain control, o = transfer cell, x = excluded (not scorable)")
    return "\n".join(rows)


__all__ = [
    "CROSS_TERRAIN_PROFILES",
    "TERRAIN_EFFECTIVE_RELIEF_M",
    "CrossTerrainCell",
    "CrossTerrainMatrix",
    "build_cross_terrain_matrix",
    "render_matrix",
    "select_viable_doses",
    "terrain_adjusted_layout",
]
