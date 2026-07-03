"""Oriented morphology cell complex used by the higher-order policy encoder.

This is the policy-side complex. It sits on the same trunk-plus-twelve-joint
skeleton that the pairwise GNN uses and adds the foot nodes, the foot-foot
coordination edges, and the 2-cells (limb modules and the support quadrilateral)
that give the higher-order encoder an up-Laplacian pathway the pairwise GNN lacks.
The pairwise GNN shares the policy interface but has its own kinematic and
symmetry graph, so it is a separate topology baseline rather than this complex
with one switch disabled; face removal is reported separately as a Hodge ablation.
"""

# This is the single topology definition used by structured policies, so the
# open, filled, and no-face variants differ only where declared here. Topology
# construction is kept separate from the neural layers so that no baseline
# receives extra state or an unmatched graph.

from __future__ import annotations

from holo.morphology.cell_complex import TROT_CYCLE, CellComplex, cycle_boundary
from holo.policies.joint_type_policy import JOINT_NAMES, LEGS


TRUNK_NODE = "trunk"


def foot_node(leg: str) -> str:
    return f"{leg}_foot"


FOOT_NODES = tuple(foot_node(leg) for leg in LEGS)
POLICY_NODES = (TRUNK_NODE, *JOINT_NAMES, *FOOT_NODES)

# foot-foot coordination edges, split by the gait family they express. the
# diagonal pair is the trot generator, the lateral pair is the pace generator,
# and the fore pair closes the support quadrilateral.
DIAGONAL_FOOT_EDGES = (("FL_foot", "RR_foot"), ("FR_foot", "RL_foot"))
LATERAL_FOOT_EDGES = (("FL_foot", "RL_foot"), ("FR_foot", "RR_foot"))
FORE_FOOT_EDGES = (("FL_foot", "FR_foot"), ("RL_foot", "RR_foot"))


def _kinematic_edges() -> tuple[tuple[str, str], ...]:
    edges: list[tuple[str, str]] = []
    for leg in LEGS:
        hip = f"{leg}_hip_joint"
        thigh = f"{leg}_thigh_joint"
        calf = f"{leg}_calf_joint"
        foot = foot_node(leg)
        edges.extend(
            (
                (TRUNK_NODE, hip),
                (hip, thigh),
                (thigh, calf),
                (calf, foot),
            )
        )
    return tuple(edges)


def _limb_closure_edges() -> tuple[tuple[str, str], ...]:
    # closes each leg's kinematic path into a cycle so the limb module is a
    # genuine 2-cell (foot -> hip closes hip -> thigh -> calf -> foot).
    return tuple((foot_node(leg), f"{leg}_hip_joint") for leg in LEGS)


def _limb_faces() -> tuple[tuple[tuple[str, str], ...], ...]:
    faces: list[tuple[tuple[str, str], ...]] = []
    for leg in LEGS:
        hip = f"{leg}_hip_joint"
        thigh = f"{leg}_thigh_joint"
        calf = f"{leg}_calf_joint"
        foot = foot_node(leg)
        faces.append(
            (
                (hip, thigh),
                (thigh, calf),
                (calf, foot),
                (foot, hip),
            )
        )
    return tuple(faces)


def _support_quadrilateral_face() -> tuple[tuple[str, str], ...]:
    # fl -> fr -> rr -> rl -> fl, the full four-foot support polygon.
    return (
        ("FL_foot", "FR_foot"),
        ("FR_foot", "RR_foot"),
        ("RR_foot", "RL_foot"),
        ("RL_foot", "FL_foot"),
    )


def _canonical_trot_face() -> tuple[tuple[str, str], ...]:
    return tuple(
        (foot_node(source), foot_node(target))
        for source, target in cycle_boundary(TROT_CYCLE)
    )


def build_policy_morphology_complex(
    *,
    homology_aware: bool = False,
    fill_gait_cycle: bool = False,
) -> CellComplex:
    """Return the trunk+joints+feet oriented cell complex for the encoder.

    The default builds the static support-polygon complex, which keeps the exact
    parameter shapes of earlier PyTorch checkpoints.  GPU training runs set
    ``homology_aware=True``: the foot K4 remains open unless an actual contact
    face is supplied dynamically.  ``fill_gait_cycle=True`` also adds the
    canonical trot loop as a face and serves as the main negative ablation.
    """
    if fill_gait_cycle and not homology_aware:
        raise ValueError("fill_gait_cycle requires homology_aware=True")
    edges = (
        *_kinematic_edges(),
        *_limb_closure_edges(),
        *DIAGONAL_FOOT_EDGES,
        *LATERAL_FOOT_EDGES,
        *FORE_FOOT_EDGES,
    )
    faces = list(_limb_faces())
    face_names = [f"limb_{leg}" for leg in LEGS]
    if homology_aware:
        if fill_gait_cycle:
            faces.append(_canonical_trot_face())
            face_names.append("filled_trot_cycle")
    else:
        faces.append(_support_quadrilateral_face())
        face_names.append("support_polygon")
    return CellComplex(
        nodes=POLICY_NODES,
        edges=edges,
        faces=tuple(faces),
        face_names=tuple(face_names),
    )


def joint_node_indices() -> tuple[int, ...]:
    """Node-complex indices of the twelve actuated joints, in policy order."""
    index_of = {node: index for index, node in enumerate(POLICY_NODES)}
    return tuple(index_of[name] for name in JOINT_NAMES)


def foot_node_indices() -> tuple[int, ...]:
    index_of = {node: index for index, node in enumerate(POLICY_NODES)}
    return tuple(index_of[name] for name in FOOT_NODES)


def trunk_node_index() -> int:
    return POLICY_NODES.index(TRUNK_NODE)
