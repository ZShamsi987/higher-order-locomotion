"""Higher-order (Hodge-inspired) morphology encoder.

Messages pass between cells of adjacent rank (node <-> edge <-> face), routed by
the oriented incidence matrices ``B1`` and ``B2`` of
:mod:`holo.morphology.policy_complex`. A representative edge update is

    x1 <- sigma( W_{0->1} B1^T x0  +  W_{2->1} B2 x2  +  W_1 x1 ),

where ``B1^T x0`` carries node information onto edges (the L1-lower pathway) and
``B2 x2`` carries face information onto edges (the L1-upper pathway). With
``use_faces=False`` the up-Laplacian pathway is removed, giving an edge-only Hodge
encoder; that still differs from the pairwise GNN because the policy complex has
explicit foot-foot coordination edges. Shapes match
:class:`~holo.encoders.gnn.PairwiseMorphologyGNNEncoder`:
``(..., 12, observation_dimension) -> (..., 12, embedding_dimension)``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from holo.morphology.policy_complex import (
    build_policy_morphology_complex,
    foot_node_indices,
    joint_node_indices,
    trunk_node_index,
)
from holo.policies.joint_type_policy import (
    JOINT_NAMES,
    JOINT_TYPES,
    SharedJointTypePolicy,
)


OBSERVATION_FEATURES = (
    "joint_position",
    "joint_velocity",
    "previous_action",
    "command_vx",
    "command_vy",
    "command_yaw_rate",
    "base_vx",
    "base_vy",
    "base_vz",
    "gravity_x",
    "gravity_y",
    "gravity_z",
)

# 0=trunk, 1=haa, 2=hfe, 3=kfe, 4=foot.
_JOINT_TYPE_TO_ID = {"HAA": 1, "HFE": 2, "KFE": 3}


def _incidence_tensor(matrix: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(matrix, dtype=np.float32))


class HigherOrderMessagePassingLayer(nn.Module):
    """One node<->edge<->face update gated by the incidence matrices."""

    def __init__(self, hidden_dimension: int, use_faces: bool = True) -> None:
        super().__init__()
        self.use_faces = use_faces

        # node update: self plus the boundary of incident edges (b1 x1).
        self.node_self = nn.Linear(hidden_dimension, hidden_dimension)
        self.node_from_edge = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.node_norm = nn.LayerNorm(hidden_dimension)

        # edge update: self plus node boundary and face coboundary messages.
        self.edge_self = nn.Linear(hidden_dimension, hidden_dimension)
        self.edge_from_node = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        if use_faces:
            self.edge_from_face = nn.Linear(
                hidden_dimension, hidden_dimension, bias=False
            )
        self.edge_norm = nn.LayerNorm(hidden_dimension)

        # face update: self plus the edge boundary (b2 transpose x1).
        if use_faces:
            self.face_self = nn.Linear(hidden_dimension, hidden_dimension)
            self.face_from_edge = nn.Linear(
                hidden_dimension, hidden_dimension, bias=False
            )
            self.face_norm = nn.LayerNorm(hidden_dimension)

        self.activation = nn.SiLU()

    @staticmethod
    def _apply(operator: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return torch.matmul(operator, features)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        face_features: torch.Tensor | None,
        b1: torch.Tensor,
        b2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        # faces first, from the current edges, in top-down settle order.
        new_faces = face_features
        if self.use_faces and face_features is not None:
            face_message = self._apply(b2.transpose(-1, -2), edge_features)
            face_update = self.face_self(face_features) + self.face_from_edge(
                face_message
            )
            new_faces = self.face_norm(
                face_features + self.activation(face_update)
            )

        # edges receive messages from nodes below and faces above.
        node_message = self._apply(b1.transpose(-1, -2), node_features)
        edge_update = self.edge_self(edge_features) + self.edge_from_node(
            node_message
        )
        if self.use_faces and new_faces is not None:
            face_to_edge = self._apply(b2, new_faces)
            edge_update = edge_update + self.edge_from_face(face_to_edge)
        new_edges = self.edge_norm(edge_features + self.activation(edge_update))

        # nodes update from the refreshed edges.
        edge_to_node = self._apply(b1, new_edges)
        node_update = self.node_self(node_features) + self.node_from_edge(
            edge_to_node
        )
        new_nodes = self.node_norm(node_features + self.activation(node_update))
        return new_nodes, new_edges, new_faces


class HigherOrderMorphologyEncoder(nn.Module):
    """Node/edge/face message passing over the morphology cell complex."""

    def __init__(
        self,
        observation_dimension: int = len(OBSERVATION_FEATURES),
        embedding_dimension: int = 32,
        hidden_dimension: int = 64,
        number_of_layers: int = 2,
        use_faces: bool = True,
    ) -> None:
        super().__init__()
        if number_of_layers < 1:
            raise ValueError("number_of_layers must be at least one")

        self.observation_dimension = observation_dimension
        self.embedding_dimension = embedding_dimension
        self.use_faces = use_faces

        complex_ = build_policy_morphology_complex()
        b1 = _incidence_tensor(complex_.incidence_b1())
        b2 = _incidence_tensor(complex_.incidence_b2())
        self.register_buffer("b1", b1)
        self.register_buffer("b2", b2)
        self.number_of_nodes = b1.shape[0]
        self.number_of_edges = b1.shape[1]
        self.number_of_faces = b2.shape[1]

        self._joint_indices = torch.tensor(joint_node_indices(), dtype=torch.long)
        self.register_buffer("joint_indices", self._joint_indices)
        self.register_buffer(
            "foot_indices", torch.tensor(foot_node_indices(), dtype=torch.long)
        )
        self.trunk_index = trunk_node_index()

        self.input_projection = nn.Linear(observation_dimension, hidden_dimension)

        node_type_ids = torch.zeros(self.number_of_nodes, dtype=torch.long)
        for policy_index, joint_type in enumerate(JOINT_TYPES):
            node_type_ids[joint_node_indices()[policy_index]] = _JOINT_TYPE_TO_ID[
                joint_type
            ]
        for foot_index in foot_node_indices():
            node_type_ids[foot_index] = 4
        self.register_buffer("node_type_ids", node_type_ids)
        self.node_type_embedding = nn.Embedding(5, hidden_dimension)

        # learned tokens represent nodes that carry no direct observation.
        self.trunk_token = nn.Parameter(torch.zeros(hidden_dimension))
        self.foot_token = nn.Parameter(torch.zeros(len(foot_node_indices()), hidden_dimension))

        self.layers = nn.ModuleList(
            HigherOrderMessagePassingLayer(hidden_dimension, use_faces=use_faces)
            for _ in range(number_of_layers)
        )
        self.output_projection = nn.Linear(hidden_dimension, embedding_dimension)

        nn.init.normal_(self.trunk_token, mean=0.0, std=0.02)
        nn.init.normal_(self.foot_token, mean=0.0, std=0.02)

    def _initial_node_features(self, joint_observations: torch.Tensor) -> torch.Tensor:
        joint_features = self.input_projection(joint_observations)
        batch_shape = joint_features.shape[:-2]
        hidden = joint_features.shape[-1]

        node_features = joint_features.new_zeros(
            (*batch_shape, self.number_of_nodes, hidden)
        )
        node_features[..., self.trunk_index, :] = self.trunk_token
        node_features[..., self.joint_indices, :] = joint_features
        node_features[..., self.foot_indices, :] = self.foot_token
        node_features = node_features + self.node_type_embedding(self.node_type_ids)
        return node_features

    def forward(self, joint_observations: torch.Tensor) -> torch.Tensor:
        if joint_observations.shape[-2] != len(JOINT_NAMES):
            raise ValueError(
                f"expected {len(JOINT_NAMES)} joints, "
                f"received {joint_observations.shape[-2]}"
            )
        if joint_observations.shape[-1] != self.observation_dimension:
            raise ValueError(
                f"expected observation dimension {self.observation_dimension}, "
                f"received {joint_observations.shape[-1]}"
            )

        node_features = self._initial_node_features(joint_observations)
        batch_shape = node_features.shape[:-2]
        hidden = node_features.shape[-1]

        # edge features start from the signed node boundary (target - source),
        # face features from the signed edge boundary.
        edge_features = torch.matmul(self.b1.transpose(0, 1), node_features)
        face_features: torch.Tensor | None = None
        if self.use_faces:
            face_features = torch.matmul(self.b2.transpose(0, 1), edge_features)

        for layer in self.layers:
            node_features, edge_features, face_features = layer(
                node_features,
                edge_features,
                face_features,
                self.b1,
                self.b2,
            )

        joint_embeddings = node_features[..., self.joint_indices, :]
        return self.output_projection(joint_embeddings)


class HigherOrderMorphologyPolicy(SharedJointTypePolicy):
    """Shared joint-type actors with the higher-order Hodge encoder."""

    def __init__(
        self,
        observation_dimension: int = len(OBSERVATION_FEATURES),
        embedding_dimension: int = 32,
        hidden_dimension: int = 64,
        number_of_layers: int = 2,
        actor_hidden_dimension: int = 32,
        use_faces: bool = True,
    ) -> None:
        encoder = HigherOrderMorphologyEncoder(
            observation_dimension=observation_dimension,
            embedding_dimension=embedding_dimension,
            hidden_dimension=hidden_dimension,
            number_of_layers=number_of_layers,
            use_faces=use_faces,
        )
        super().__init__(
            observation_dimension=observation_dimension,
            embedding_dimension=embedding_dimension,
            actor_hidden_dimension=actor_hidden_dimension,
            encoder=encoder,
        )
