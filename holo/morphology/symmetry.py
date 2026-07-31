# Quadruped leg permutations, used to test equivariance explicitly rather than
# assuming symmetry from matching output shapes.
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from holo.morphology.cell_complex import FOOT_NAMES, FULL_FOOT_EDGES, OrientedEdge


@dataclass(frozen=True)
class SymmetryOperation:
    name: str
    foot_map: Mapping[str, str]

    def apply_foot(self, foot: str) -> str:
        return self.foot_map[foot]


IDENTITY = SymmetryOperation(
    "identity",
    {"FL": "FL", "FR": "FR", "RL": "RL", "RR": "RR"},
)
LEFT_RIGHT = SymmetryOperation(
    "left_right",
    {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"},
)
FORE_AFT = SymmetryOperation(
    "fore_aft",
    {"FL": "RL", "FR": "RR", "RL": "FL", "RR": "FR"},
)
DIAGONAL = SymmetryOperation(
    "diagonal",
    {"FL": "RR", "FR": "RL", "RL": "FR", "RR": "FL"},
)

QUADRUPED_SYMMETRIES = (IDENTITY, LEFT_RIGHT, FORE_AFT, DIAGONAL)

# Wrong-group control for the symmetry ablation. This C4 action has the same
# four-element orbit and therefore the same constraint density as the physical
# Klein-four action above, but its quarter-turns map the robot's fore-aft axis
# to its lateral axis without rotating body-frame sensors or exchanging HAA/HFE
# coordinates, so it is not a symmetry of a quadruped's morphology. If this
# constraint transfers as well as the physical action, the benefit is generic
# regularisation rather than symmetry alignment.
WRONG_CYCLIC_0 = IDENTITY
WRONG_CYCLIC_1 = SymmetryOperation(
    "wrong_cycle_1",
    {"FL": "FR", "FR": "RR", "RR": "RL", "RL": "FL"},
)
WRONG_CYCLIC_2 = SymmetryOperation(
    "wrong_cycle_2",
    {"FL": "RR", "FR": "RL", "RR": "FL", "RL": "FR"},
)
WRONG_CYCLIC_3 = SymmetryOperation(
    "wrong_cycle_3",
    {"FL": "RL", "FR": "FL", "RR": "FR", "RL": "RR"},
)
WRONG_CYCLIC_GROUP = (
    WRONG_CYCLIC_0,
    WRONG_CYCLIC_1,
    WRONG_CYCLIC_2,
    WRONG_CYCLIC_3,
)


def compose(
    first: SymmetryOperation,
    second: SymmetryOperation,
) -> SymmetryOperation:
    """Return first after second."""
    mapping = {
        foot: first.apply_foot(second.apply_foot(foot))
        for foot in FOOT_NAMES
    }
    for operation in QUADRUPED_SYMMETRIES:
        if dict(operation.foot_map) == mapping:
            return operation
    return SymmetryOperation(f"{first.name}_after_{second.name}", mapping)


def permute_edge_signal(
    edge_signal: np.ndarray,
    operation: SymmetryOperation,
    edges: Sequence[OrientedEdge] = FULL_FOOT_EDGES,
) -> np.ndarray:
    """Permute an oriented edge signal under a foot symmetry."""
    values = np.asarray(edge_signal, dtype=float)
    if values.shape != (len(edges),):
        raise ValueError(
            f"expected edge signal shape {(len(edges),)}, received {values.shape}"
        )

    edge_index = {edge: index for index, edge in enumerate(edges)}
    result = np.zeros_like(values)
    for source_index, (source, target) in enumerate(edges):
        mapped_edge = (operation.apply_foot(source), operation.apply_foot(target))
        if mapped_edge in edge_index:
            result[edge_index[mapped_edge]] = values[source_index]
        else:
            reversed_edge = (mapped_edge[1], mapped_edge[0])
            result[edge_index[reversed_edge]] = -values[source_index]
    return result
