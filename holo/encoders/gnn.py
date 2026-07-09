# Pairwise morphology message passing and the shared policy used as the graph
# baseline against the attention and higher-order Hodge models.
import torch
from torch import nn

from holo.morphology.morphology_graph import (
    MorphologyGraph,
    MorphologyGraphConfig,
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

NODE_NAMES = ("trunk", *JOINT_NAMES)
NODE_NAME_TO_INDEX = {
    node_name: index for index, node_name in enumerate(NODE_NAMES)
}


def build_normalized_morphology_adjacency() -> torch.Tensor:
    """Build a bidirectional, symmetrically normalized morphology adjacency."""
    morphology = MorphologyGraph(
        MorphologyGraphConfig(
            include_links=False,
            include_feet=False,
            include_fore_aft_symmetry=False,
        )
    )
    adjacency = torch.zeros(
        len(NODE_NAMES),
        len(NODE_NAMES),
        dtype=torch.float32,
    )

    for source, target in morphology.actuated_joint_subgraph().edges:
        source_index = NODE_NAME_TO_INDEX[source]
        target_index = NODE_NAME_TO_INDEX[target]
        adjacency[source_index, target_index] = 1.0
        adjacency[target_index, source_index] = 1.0

    degrees = adjacency.sum(dim=1)
    if torch.any(degrees == 0):
        isolated_nodes = [
            NODE_NAMES[index]
            for index in torch.where(degrees == 0)[0].tolist()
        ]
        raise ValueError(f"isolated morphology nodes: {isolated_nodes}")

    inverse_sqrt_degree = degrees.rsqrt()
    return (
        inverse_sqrt_degree[:, None]
        * adjacency
        * inverse_sqrt_degree[None, :]
    )


class PairwiseMessagePassingLayer(nn.Module):
    """One self-plus-neighbor morphology message-passing layer."""

    def __init__(self, hidden_dimension: int) -> None:
        super().__init__()
        self.self_projection = nn.Linear(hidden_dimension, hidden_dimension)
        self.neighbor_projection = nn.Linear(
            hidden_dimension,
            hidden_dimension,
            bias=False,
        )
        self.activation = nn.SiLU()
        self.normalization = nn.LayerNorm(hidden_dimension)

    def forward(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        neighbor_features = torch.matmul(adjacency, node_features)
        update = (
            self.self_projection(node_features)
            + self.neighbor_projection(neighbor_features)
        )
        return self.normalization(node_features + self.activation(update))


class PairwiseMorphologyGNNEncoder(nn.Module):
    """Encodes 12 joints using pairwise messages over the 13-node morphology."""

    def __init__(
        self,
        observation_dimension: int = len(OBSERVATION_FEATURES),
        embedding_dimension: int = 32,
        hidden_dimension: int = 64,
        number_of_layers: int = 2,
    ) -> None:
        super().__init__()
        if number_of_layers < 1:
            raise ValueError("number_of_layers must be at least one")

        self.observation_dimension = observation_dimension
        self.embedding_dimension = embedding_dimension
        self.input_projection = nn.Linear(
            observation_dimension,
            hidden_dimension,
        )

        # 0=trunk, 1=haa, 2=hfe, 3=kfe.
        joint_type_to_id = {"HAA": 1, "HFE": 2, "KFE": 3}
        node_type_ids = torch.tensor(
            [0, *(joint_type_to_id[joint_type] for joint_type in JOINT_TYPES)],
            dtype=torch.long,
        )
        self.register_buffer("node_type_ids", node_type_ids)
        self.node_type_embedding = nn.Embedding(4, hidden_dimension)

        # the policy input contains joint observations only. the trunk is a
        # learned graph token that communicates with the four hip joints.
        self.trunk_token = nn.Parameter(torch.zeros(hidden_dimension))

        self.layers = nn.ModuleList(
            PairwiseMessagePassingLayer(hidden_dimension)
            for _ in range(number_of_layers)
        )
        self.output_projection = nn.Linear(
            hidden_dimension,
            embedding_dimension,
        )
        self.register_buffer(
            "adjacency",
            build_normalized_morphology_adjacency(),
        )

        nn.init.normal_(self.trunk_token, mean=0.0, std=0.02)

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

        joint_features = self.input_projection(joint_observations)
        trunk_shape = (*joint_features.shape[:-2], 1, joint_features.shape[-1])
        trunk_features = self.trunk_token.expand(trunk_shape)
        node_features = torch.cat((trunk_features, joint_features), dim=-2)
        node_features = (
            node_features + self.node_type_embedding(self.node_type_ids)
        )

        for layer in self.layers:
            node_features = layer(node_features, self.adjacency)

        # the trunk supports communication but does not receive an action.
        joint_embeddings = node_features[..., 1:, :]
        return self.output_projection(joint_embeddings)


class PairwiseMorphologyPolicy(SharedJointTypePolicy):
    """Shared joint-type actors with a pairwise morphology GNN encoder."""

    def __init__(
        self,
        observation_dimension: int = len(OBSERVATION_FEATURES),
        embedding_dimension: int = 32,
        hidden_dimension: int = 64,
        number_of_gnn_layers: int = 2,
        actor_hidden_dimension: int = 32,
    ) -> None:
        encoder = PairwiseMorphologyGNNEncoder(
            observation_dimension=observation_dimension,
            embedding_dimension=embedding_dimension,
            hidden_dimension=hidden_dimension,
            number_of_layers=number_of_gnn_layers,
        )
        super().__init__(
            observation_dimension=observation_dimension,
            embedding_dimension=embedding_dimension,
            actor_hidden_dimension=actor_hidden_dimension,
            encoder=encoder,
        )


def create_fake_observations(
    batch_size: int = 4,
    seed: int = 11,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(
        batch_size,
        len(JOINT_NAMES),
        len(OBSERVATION_FEATURES),
        generator=generator,
    )
