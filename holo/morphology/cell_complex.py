# Oriented cells, support faces, and gait cycles shared by the toy derivations
# and the homology-aware policy variants.
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import numpy as np


OrientedEdge = tuple[str, str]
OrientedFace = tuple[OrientedEdge, ...]

FOOT_NAMES = ("FL", "FR", "RL", "RR")
FOOT_POLYGON_ORDER = ("FL", "FR", "RR", "RL")
FULL_FOOT_EDGES: tuple[OrientedEdge, ...] = tuple(combinations(FOOT_NAMES, 2))
TROT_CYCLE = ("FL", "RR", "FR", "RL")
PACE_CYCLE = ("FL", "RL", "RR", "FR")


@dataclass(frozen=True)
class CellComplex:
    """Small oriented 2D cell complex for the morphology demos."""

    nodes: tuple[str, ...]
    edges: tuple[OrientedEdge, ...]
    faces: tuple[OrientedFace, ...]
    face_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.face_names) != len(self.faces):
            raise ValueError("face_names and faces must have equal length")
        node_set = set(self.nodes)
        edge_set = {edge for edge in self.edges}
        reversed_edge_set = {(target, source) for source, target in self.edges}

        for source, target in self.edges:
            if source not in node_set or target not in node_set:
                raise ValueError(f"edge {(source, target)!r} uses unknown node")

        for face in self.faces:
            for oriented_edge in face:
                if (
                    oriented_edge not in edge_set
                    and oriented_edge not in reversed_edge_set
                ):
                    raise ValueError(
                        f"face edge {oriented_edge!r} is not in the 1-skeleton"
                    )

    def node_index(self) -> dict[str, int]:
        return {node: index for index, node in enumerate(self.nodes)}

    def edge_index(self) -> dict[OrientedEdge, int]:
        return {edge: index for index, edge in enumerate(self.edges)}

    def incidence_b1(self) -> np.ndarray:
        """Return node-edge incidence with -1 at source and +1 at target."""
        node_index = self.node_index()
        matrix = np.zeros((len(self.nodes), len(self.edges)), dtype=float)
        for edge_column, (source, target) in enumerate(self.edges):
            matrix[node_index[source], edge_column] = -1.0
            matrix[node_index[target], edge_column] = 1.0
        return matrix

    def incidence_b2(self) -> np.ndarray:
        """Return edge-face incidence using the stored edge orientations."""
        edge_index = self.edge_index()
        matrix = np.zeros((len(self.edges), len(self.faces)), dtype=float)
        for face_column, face in enumerate(self.faces):
            for source, target in face:
                if (source, target) in edge_index:
                    matrix[edge_index[(source, target)], face_column] += 1.0
                else:
                    matrix[edge_index[(target, source)], face_column] -= 1.0
        return matrix


def make_one_leg_limb_complex() -> CellComplex:
    """Return the one-leg limb-module complex: HAA, HFE, KFE, foot bounding one face."""
    nodes = ("HAA", "HFE", "KFE", "foot")
    edges = (
        ("HAA", "HFE"),
        ("HFE", "KFE"),
        ("KFE", "foot"),
        ("foot", "HAA"),
    )
    faces = (edges,)
    return CellComplex(
        nodes=nodes,
        edges=edges,
        faces=faces,
        face_names=("limb_module",),
    )


def make_support_polygon_complex(
    contacts: dict[str, bool] | Sequence[str],
) -> CellComplex:
    """Build a stance-foot support complex from active contacts."""
    # Face orientation must not depend on dict insertion order or caller order,
    # otherwise the same stance set would yield different B2 signs.
    stance_feet = active_contact_feet(contacts)

    if len(stance_feet) < 2:
        return CellComplex(stance_feet, (), (), ())

    edges = tuple(combinations(stance_feet, 2))
    faces: tuple[OrientedFace, ...]
    face_names: tuple[str, ...]
    if len(stance_feet) >= 3:
        boundary = tuple(
            (stance_feet[index], stance_feet[(index + 1) % len(stance_feet)])
            for index in range(len(stance_feet))
        )
        faces = (boundary,)
        face_names = ("support_polygon",)
    else:
        faces = ()
        face_names = ()

    return CellComplex(
        nodes=stance_feet,
        edges=edges,
        faces=faces,
        face_names=face_names,
    )


def active_contact_feet(
    contacts: dict[str, bool] | Sequence[str] | None,
) -> tuple[str, ...]:
    """Return active contact feet in the robot's clockwise support order."""
    if contacts is None:
        return ()
    if isinstance(contacts, dict):
        active = {foot for foot, is_active in contacts.items() if is_active}
    else:
        active = set(contacts)

    unknown_feet = active.difference(FOOT_NAMES)
    if unknown_feet:
        raise ValueError(f"unknown contact feet: {sorted(unknown_feet)!r}")
    return tuple(foot for foot in FOOT_POLYGON_ORDER if foot in active)


def cycle_boundary(cycle: Sequence[str]) -> OrientedFace:
    """Convert a cyclic node ordering into oriented boundary edges."""
    if len(cycle) < 2:
        return ()
    return tuple(
        (cycle[index], cycle[(index + 1) % len(cycle)])
        for index in range(len(cycle))
    )


def make_homology_aware_foot_complex(
    contacts: dict[str, bool] | Sequence[str] | None = None,
    *,
    fill_support: bool = True,
) -> CellComplex:
    """Build the homology-aware K4 foot complex.

    The full foot-foot graph is always present. Contact-defined support
    polygons are filled as 2-cells, while the intended gait cycles remain open.
    """
    stance_feet = active_contact_feet(contacts)
    faces: tuple[OrientedFace, ...] = ()
    face_names: tuple[str, ...] = ()

    if fill_support and len(stance_feet) >= 3:
        faces = (cycle_boundary(stance_feet),)
        face_names = ("support_" + "_".join(stance_feet),)

    return CellComplex(
        nodes=FOOT_NAMES,
        edges=FULL_FOOT_EDGES,
        faces=faces,
        face_names=face_names,
    )


def make_four_leg_gait_cycle() -> CellComplex:
    """Return the cyclic gait signal loop FL -> RR -> FR -> RL -> FL, with no face."""
    nodes = ("FL", "RR", "FR", "RL")
    edges = (
        ("FL", "RR"),
        ("RR", "FR"),
        ("FR", "RL"),
        ("RL", "FL"),
    )
    return CellComplex(nodes=nodes, edges=edges, faces=(), face_names=())
