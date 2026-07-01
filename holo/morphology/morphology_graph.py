# Canonical trunk, joint, link, and foot graph used by visualization and the
# pairwise graph encoders.
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import networkx as nx

LEGS = ("FL", "FR", "RL", "RR")
JOINT_PARTS = ("hip", "thigh", "calf")

JOINT_TYPES = {
    "hip": "HAA",  # hip abduction/adduction
    "thigh": "HFE",  # hip flexion/extension
    "calf": "KFE",  # knee flexion/extension
}

LATERAL_SYMMETRY_PAIRS = (("FL", "FR"), ("RL", "RR"))
FORE_AFT_SYMMETRY_PAIRS = (("FL", "RL"), ("FR", "RR"))


@dataclass(frozen=True)
class MorphologyGraphConfig:
    """Controls how much of the robot skeleton is exposed in the graph."""

    include_links: bool = True
    include_feet: bool = True
    include_fore_aft_symmetry: bool = True


class MorphologyGraph:
    """Hard-coded Unitree Go1 morphology graph.

    The full graph exposes trunk, joint, link, and foot nodes. Policies that
    expect the 13-node input (trunk plus twelve joints) can request a joint-only
    graph.
    """

    def __init__(
        self,
        config: MorphologyGraphConfig | None = None,
        *,
        include_links: bool | None = None,
        include_feet: bool | None = None,
    ) -> None:
        if config is None:
            default_config = MorphologyGraphConfig()
            config = MorphologyGraphConfig(
                include_links=(
                    default_config.include_links
                    if include_links is None
                    else include_links
                ),
                include_feet=(
                    default_config.include_feet
                    if include_feet is None
                    else include_feet
                ),
                include_fore_aft_symmetry=(
                    default_config.include_fore_aft_symmetry
                ),
            )
        self.config = config
        self.graph = nx.DiGraph()
        self.build_skeleton()
        self.add_symmetry_edges()
        self.add_diagonal_edges()

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(
            f"{leg}_{part}_joint"
            for leg in LEGS
            for part in JOINT_PARTS
        )

    @property
    def foot_names(self) -> tuple[str, ...]:
        return tuple(f"{leg}_foot" for leg in LEGS)

    @property
    def kinematic_edges(self) -> list[tuple[str, str]]:
        return self.edges_of_type("kinematic")

    @property
    def symmetry_edges(self) -> list[tuple[str, str]]:
        return self.edges_of_type("symmetry")

    @property
    def diagonal_edges(self) -> list[tuple[str, str]]:
        return self.edges_of_type("diagonal")

    def edges_of_type(self, edge_type: str) -> list[tuple[str, str]]:
        return [
            (source, target)
            for source, target, data in self.graph.edges(data=True)
            if data["edge_type"] == edge_type
        ]

    def actuated_joint_subgraph(self) -> nx.DiGraph:
        """Return the trunk-plus-joints graph used by the GNN policy."""
        keep = ("trunk", *self.joint_names)
        return self.graph.subgraph(keep).copy()

    def build_skeleton(self) -> None:
        self.graph.add_node("trunk", node_type="trunk")

        for leg in LEGS:
            previous_node = "trunk"
            for part in JOINT_PARTS:
                joint = f"{leg}_{part}_joint"
                self.graph.add_node(
                    joint,
                    node_type="joint",
                    joint_type=JOINT_TYPES[part],
                    leg=leg,
                    part=part,
                )
                self.graph.add_edge(
                    previous_node,
                    joint,
                    edge_type="kinematic",
                )

                if self.config.include_links:
                    link = f"{leg}_{part}_link"
                    self.graph.add_node(
                        link,
                        node_type="link",
                        leg=leg,
                        part=part,
                    )
                    self.graph.add_edge(
                        joint,
                        link,
                        edge_type="kinematic",
                    )
                    previous_node = link
                else:
                    previous_node = joint

            if self.config.include_feet:
                foot = f"{leg}_foot"
                self.graph.add_node(foot, node_type="foot", leg=leg)
                self.graph.add_edge(
                    previous_node,
                    foot,
                    edge_type="kinematic",
                )

    def add_symmetry_edges(self) -> None:
        leg_pairs: Iterable[tuple[str, str]] = LATERAL_SYMMETRY_PAIRS
        if self.config.include_fore_aft_symmetry:
            leg_pairs = (*LATERAL_SYMMETRY_PAIRS, *FORE_AFT_SYMMETRY_PAIRS)

        for left_leg, right_leg in leg_pairs:
            for part in JOINT_PARTS:
                self.graph.add_edge(
                    f"{left_leg}_{part}_joint",
                    f"{right_leg}_{part}_joint",
                    edge_type="symmetry",
                    directed=False,
                )

    def add_diagonal_edges(self) -> None:
        for source, target in (
            ("FL_foot", "RR_foot"),
            ("FR_foot", "RL_foot"),
        ):
            if source in self.graph and target in self.graph:
                self.graph.add_edge(
                    source,
                    target,
                    edge_type="diagonal",
                    directed=False,
                )
