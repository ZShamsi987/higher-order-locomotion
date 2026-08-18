"""Joint-level cell complex for a 12-DoF quadruped, with oriented incidence operators.

Unlike :mod:`holo.morphology.cell_complex`, whose 0-cells are feet, the 0-cells
here are actuated joints, because the degradation study asks how lost actuation
at one joint is compensated by the others::

    0-cells (12)  one per actuated joint: 4 legs x {HAA, HFE, KFE}
    1-cells (16)  8 serial couplings  (HAA-HFE and HFE-KFE, per leg)
                  4 hip-ring couplings (the four HAA joints around the trunk)
                  4 virtual closures  (HAA-KFE, per leg)
    2-cells (5)   4 limb faces (one per leg) + 1 body face (the hip ring)

A leg's serial chain is a path and bounds nothing, so a virtual HAA-KFE edge
closes it into a triangle that can carry a limb face; these edges are flagged in
:attr:`Go1CellComplex.edge_is_virtual`. Edges are oriented tail to head
(``B1 = -1`` at the tail, ``+1`` at the head) and ``B2[edge, face]`` is the
edge's sign in the face cycle. :func:`build_go1_cell_complex` asserts
``B1 @ B2 == 0``, which the Hodge Laplacians in :mod:`holo.degradation.propagation`
need in order to be well-posed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# Leg order is fixed project-wide as front-left, front-right, rear-left,
# rear-right. Any change here silently permutes every learned weight, so the
# constant is defined once and imported everywhere rather than re-typed.
LEG_NAMES: tuple[str, ...] = ("FL", "FR", "RL", "RR")

# Joint order within a leg, proximal to distal:
#   HAA  hip abduction/adduction  (swings the leg sideways)
#   HFE  hip flexion/extension    (swings the leg fore/aft)
#   KFE  knee flexion/extension   (extends or folds the shank)
JOINT_NAMES_PER_LEG: tuple[str, ...] = ("HAA", "HFE", "KFE")

NUMBER_OF_LEGS = len(LEG_NAMES)
JOINTS_PER_LEG = len(JOINT_NAMES_PER_LEG)
NUMBER_OF_JOINTS = NUMBER_OF_LEGS * JOINTS_PER_LEG  # 12

# The hip ring is traversed as a single closed loop around the trunk. Going
# FL -> FR -> RR -> RL -> FL walks the perimeter without crossing the diagonal,
# which is what makes the four hip edges bound exactly one face.
HIP_RING_ORDER: tuple[str, ...] = ("FL", "FR", "RR", "RL")


def joint_index(leg: str, joint: str) -> int:
    """Return the 0-cell index of ``joint`` on ``leg``.

    Nodes are laid out leg-major so that a leg's three joints are contiguous:
    ``FL_HAA, FL_HFE, FL_KFE, FR_HAA, ...``. Contiguity matters because the
    per-joint feature matrix in :mod:`holo.degradation.features` is built by
    reshaping a flat observation, and a leg-major layout makes that reshape a
    view rather than a gather.
    """
    if leg not in LEG_NAMES:
        raise ValueError(f"unknown leg {leg!r}; expected one of {LEG_NAMES}")
    if joint not in JOINT_NAMES_PER_LEG:
        raise ValueError(
            f"unknown joint {joint!r}; expected one of {JOINT_NAMES_PER_LEG}"
        )
    return LEG_NAMES.index(leg) * JOINTS_PER_LEG + JOINT_NAMES_PER_LEG.index(joint)


def joint_name(index: int) -> str:
    """Inverse of :func:`joint_index`, e.g. ``0 -> "FL_HAA"``."""
    if not 0 <= index < NUMBER_OF_JOINTS:
        raise ValueError(f"joint index {index} outside [0, {NUMBER_OF_JOINTS})")
    leg = LEG_NAMES[index // JOINTS_PER_LEG]
    joint = JOINT_NAMES_PER_LEG[index % JOINTS_PER_LEG]
    return f"{leg}_{joint}"


@dataclass(frozen=True)
class Go1CellComplex:
    """An immutable joint-level cell complex plus its incidence operators.

    Attributes
    ----------
    edges:
        ``(tail_node, head_node)`` pairs, in the order used by the columns of
        ``boundary_1`` and the rows of ``boundary_2``.
    edge_names:
        Human-readable labels, e.g. ``"FL_HAA->FL_HFE"``. Used in diagnostics and
        figures so an edge index never has to be decoded by hand.
    edge_is_virtual:
        ``True`` for the four topological closures that carry no physical link.
    faces:
        For each face, the signed edge cycle bounding it as
        ``((edge_index, sign), ...)``.
    face_names:
        ``"limb_FL" ... "limb_RR"`` and ``"body_hip_ring"``.
    boundary_1:
        ``B1``, shape ``(12, 16)``. Maps edge signals to node signals.
    boundary_2:
        ``B2``, shape ``(16, 5)``. Maps face signals to edge signals.
    """

    edges: tuple[tuple[int, int], ...]
    edge_names: tuple[str, ...]
    edge_is_virtual: tuple[bool, ...]
    faces: tuple[tuple[tuple[int, int], ...], ...]
    face_names: tuple[str, ...]
    boundary_1: np.ndarray
    boundary_2: np.ndarray

    @property
    def number_of_nodes(self) -> int:
        return int(self.boundary_1.shape[0])

    @property
    def number_of_edges(self) -> int:
        return int(self.boundary_1.shape[1])

    @property
    def number_of_faces(self) -> int:
        return int(self.boundary_2.shape[1])

    def describe(self) -> str:
        """Return a short human-readable summary, handy in logs and notebooks."""
        return (
            f"Go1CellComplex(nodes={self.number_of_nodes}, "
            f"edges={self.number_of_edges}, faces={self.number_of_faces})"
        )


def _serial_edges() -> list[tuple[tuple[int, int], str, bool]]:
    """The eight real edges running proximal-to-distal within each leg.

    Two per leg: HAA -> HFE and HFE -> KFE. These are the actual kinematic
    couplings; torque at one directly changes the workspace available to the next.
    """
    built: list[tuple[tuple[int, int], str, bool]] = []
    for leg in LEG_NAMES:
        for proximal, distal in (("HAA", "HFE"), ("HFE", "KFE")):
            tail = joint_index(leg, proximal)
            head = joint_index(leg, distal)
            built.append(((tail, head), f"{leg}_{proximal}->{leg}_{distal}", False))
    return built


def _virtual_closure_edges() -> list[tuple[tuple[int, int], str, bool]]:
    """The four HAA -> KFE closures, one per leg.

    Without these a leg is an open path and bounds no face. Each closure turns
    its leg into a triangle so a rank-2 limb cell exists. Flagged virtual because
    no physical link spans hip to knee directly.
    """
    built: list[tuple[tuple[int, int], str, bool]] = []
    for leg in LEG_NAMES:
        tail = joint_index(leg, "HAA")
        head = joint_index(leg, "KFE")
        built.append(((tail, head), f"{leg}_HAA->{leg}_KFE(virtual)", True))
    return built


def _hip_ring_edges() -> list[tuple[tuple[int, int], str, bool]]:
    """The four edges closing the loop through the hip abduction joints.

    Traversed in :data:`HIP_RING_ORDER` so the four edges form one simple cycle
    around the trunk. This cycle is the boundary of the single body face.
    """
    built: list[tuple[tuple[int, int], str, bool]] = []
    for position, leg in enumerate(HIP_RING_ORDER):
        next_leg = HIP_RING_ORDER[(position + 1) % len(HIP_RING_ORDER)]
        tail = joint_index(leg, "HAA")
        head = joint_index(next_leg, "HAA")
        built.append(((tail, head), f"{leg}_HAA->{next_leg}_HAA", False))
    return built


def build_go1_cell_complex() -> Go1CellComplex:
    """Construct the 12/16/5 complex and its incidence operators.

    The construction is fully deterministic (no seed, no configuration), so
    every model, test, and figure in the study refers to the same topology. The
    returned arrays are read-only so a caller cannot mutate shared structure in
    place.
    """
    # Order matters: serial, then virtual, then hip ring. Face cycles below index
    # edges by position, so reordering here without updating them breaks B1 @ B2.
    edge_specifications = _serial_edges() + _virtual_closure_edges() + _hip_ring_edges()

    edges = tuple(specification[0] for specification in edge_specifications)
    edge_names = tuple(specification[1] for specification in edge_specifications)
    edge_is_virtual = tuple(specification[2] for specification in edge_specifications)

    number_of_edges = len(edges)

    # ---- B1: node-edge incidence -------------------------------------------
    boundary_1 = np.zeros((NUMBER_OF_JOINTS, number_of_edges), dtype=np.float32)
    for column, (tail, head) in enumerate(edges):
        boundary_1[tail, column] = -1.0
        boundary_1[head, column] = +1.0

    # ---- Face cycles --------------------------------------------------------
    # A limb face is the triangle  HAA->HFE  +  HFE->KFE  -  HAA->KFE.
    # The minus sign is what closes the loop: walking out along the two serial
    # edges and back along the virtual closure returns to the start, so the
    # signed sum of the three edges has empty boundary.
    faces: list[tuple[tuple[int, int], ...]] = []
    face_names: list[str] = []
    for leg_position, leg in enumerate(LEG_NAMES):
        serial_haa_to_hfe = leg_position * 2
        serial_hfe_to_kfe = leg_position * 2 + 1
        virtual_haa_to_kfe = len(_serial_edges()) + leg_position
        faces.append(
            (
                (serial_haa_to_hfe, +1),
                (serial_hfe_to_kfe, +1),
                (virtual_haa_to_kfe, -1),
            )
        )
        face_names.append(f"limb_{leg}")

    # The body face is the hip ring traversed once in its stored direction, so
    # every one of its four edges carries sign +1.
    hip_ring_offset = len(_serial_edges()) + len(_virtual_closure_edges())
    faces.append(
        tuple((hip_ring_offset + position, +1) for position in range(NUMBER_OF_LEGS))
    )
    face_names.append("body_hip_ring")

    # ---- B2: edge-face incidence -------------------------------------------
    boundary_2 = np.zeros((number_of_edges, len(faces)), dtype=np.float32)
    for column, cycle in enumerate(faces):
        for edge_position, sign in cycle:
            boundary_2[edge_position, column] = float(sign)

    complex_ = Go1CellComplex(
        edges=edges,
        edge_names=edge_names,
        edge_is_virtual=edge_is_virtual,
        faces=tuple(faces),
        face_names=tuple(face_names),
        boundary_1=boundary_1,
        boundary_2=boundary_2,
    )

    verify_boundary_composition_is_zero(complex_)

    # Freeze the operators. They are shared by every actor instance, and an
    # accidental in-place edit would corrupt all of them at once.
    boundary_1.setflags(write=False)
    boundary_2.setflags(write=False)
    return complex_


def verify_boundary_composition_is_zero(complex_: Go1CellComplex) -> None:
    """Assert ``B1 @ B2 == 0``, the defining property of a chain complex.

    Raises
    ------
    ValueError
        If any entry is non-zero, with the offending (node, face) pairs named.
        A violation means a face cycle is not actually closed, which would make
        the rank-1 Hodge Laplacian ill-posed and every downstream message wrong.
    """
    composition = complex_.boundary_1 @ complex_.boundary_2
    if np.any(composition != 0.0):
        offenders = [
            f"{joint_name(node)}/{complex_.face_names[face]}={composition[node, face]:+g}"
            for node, face in zip(*np.nonzero(composition))
        ]
        raise ValueError(
            "boundary of boundary is not zero; face cycles are not closed: "
            + ", ".join(offenders)
        )


def leg_of_joint(index: int) -> str:
    """Return the leg name owning joint ``index``."""
    return LEG_NAMES[index // JOINTS_PER_LEG]


def joint_type_of(index: int) -> str:
    """Return ``"HAA"``, ``"HFE"``, or ``"KFE"`` for joint ``index``."""
    return JOINT_NAMES_PER_LEG[index % JOINTS_PER_LEG]


def joints_of_leg(leg: str) -> tuple[int, ...]:
    """Return the three joint indices belonging to ``leg``, proximal to distal."""
    return tuple(joint_index(leg, joint) for joint in JOINT_NAMES_PER_LEG)


def summarize_complex(complex_: Go1CellComplex) -> str:
    """Render the full topology as text, for logs, tests, and figure captions."""
    lines = [complex_.describe(), "", "edges:"]
    for position, name in enumerate(complex_.edge_names):
        marker = " (virtual)" if complex_.edge_is_virtual[position] else ""
        lines.append(f"  [{position:2d}] {name}{marker}")
    lines.append("")
    lines.append("faces:")
    for position, name in enumerate(complex_.face_names):
        cycle = complex_.faces[position]
        rendered = " ".join(
            f"{'+' if sign > 0 else '-'}{complex_.edge_names[edge]}" for edge, sign in cycle
        )
        lines.append(f"  [{position}] {name}: {rendered}")
    return "\n".join(lines)


def incidence_operators(
    complex_: Go1CellComplex | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience accessor returning ``(B1, B2)``, building the complex if needed."""
    resolved = complex_ if complex_ is not None else build_go1_cell_complex()
    return resolved.boundary_1, resolved.boundary_2


def static_joint_descriptors(complex_: Go1CellComplex | None = None) -> np.ndarray:
    """Return the fixed per-joint identity features, shape ``(12, 5)``.

    These are constant across time and episodes; they tell an otherwise
    weight-shared per-joint network which joint it is looking at. Without them
    a shared-weight actor cannot distinguish a front-left knee from a rear-right
    hip, and every leg would receive identical commands.

    The five columns are::

        0  is_front       1.0 for FL/FR, 0.0 for RL/RR
        1  is_left        1.0 for FL/RL, 0.0 for FR/RR
        2  is_hip_abduction   one-hot over joint type
        3  is_hip_flexion
        4  is_knee_flexion

    Front/left indicators are used rather than a 4-way leg one-hot because they
    expose the two reflection axes of the body directly, the same factorisation
    the symmetry-equivariant encoders use.
    """
    del complex_  # descriptors depend only on the fixed joint ordering
    descriptors = np.zeros((NUMBER_OF_JOINTS, 5), dtype=np.float32)
    for index in range(NUMBER_OF_JOINTS):
        leg = leg_of_joint(index)
        joint_type = joint_type_of(index)
        descriptors[index, 0] = 1.0 if leg in ("FL", "FR") else 0.0
        descriptors[index, 1] = 1.0 if leg in ("FL", "RL") else 0.0
        descriptors[index, 2] = 1.0 if joint_type == "HAA" else 0.0
        descriptors[index, 3] = 1.0 if joint_type == "HFE" else 0.0
        descriptors[index, 4] = 1.0 if joint_type == "KFE" else 0.0
    descriptors.setflags(write=False)
    return descriptors


__all__ = [
    "Go1CellComplex",
    "HIP_RING_ORDER",
    "JOINTS_PER_LEG",
    "JOINT_NAMES_PER_LEG",
    "LEG_NAMES",
    "NUMBER_OF_JOINTS",
    "NUMBER_OF_LEGS",
    "build_go1_cell_complex",
    "incidence_operators",
    "joint_index",
    "joint_name",
    "joint_type_of",
    "joints_of_leg",
    "leg_of_joint",
    "static_joint_descriptors",
    "summarize_complex",
    "verify_boundary_composition_is_zero",
]
