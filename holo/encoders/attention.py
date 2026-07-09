"""Attention-over-modules encoder used as a strong baseline.

This module keeps the same policy-side contract as the pairwise GNN and Hodge
encoders:

    (..., 12, observation_dimension) -> (..., 12, embedding_dimension)

The attention operates over the trunk plus twelve actuated joint modules. A
learned hop-distance bias gives the transformer a morphology-aware prior while
still allowing every module to attend globally, which makes it a useful strong
baseline against graph-only and Hodge message passing.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from holo.encoders.gnn import (
    NODE_NAMES,
    build_normalized_morphology_adjacency,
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


def build_morphology_hop_indices(max_hops: int = 4) -> torch.Tensor:
    """Return clipped shortest-path hop counts over the policy modules."""
    adjacency = (build_normalized_morphology_adjacency() > 0).cpu().numpy()
    number_of_nodes = adjacency.shape[0]
    distances = np.full(
        (number_of_nodes, number_of_nodes),
        max_hops,
        dtype=np.int64,
    )
    np.fill_diagonal(distances, 0)
    distances[adjacency] = 1

    for via in range(number_of_nodes):
        for source in range(number_of_nodes):
            candidate = distances[source, via] + distances[via]
            distances[source] = np.minimum(distances[source], candidate)

    return torch.from_numpy(np.clip(distances, 0, max_hops))


class MorphologyAttentionLayer(nn.Module):
    """One global module-attention block with a morphology hop bias."""

    def __init__(
        self,
        hidden_dimension: int,
        number_of_heads: int,
        feedforward_multiplier: int = 2,
    ) -> None:
        super().__init__()
        if hidden_dimension % number_of_heads != 0:
            raise ValueError("hidden_dimension must be divisible by number_of_heads")

        self.hidden_dimension = hidden_dimension
        self.number_of_heads = number_of_heads
        self.head_dimension = hidden_dimension // number_of_heads

        self.query_key_value = nn.Linear(hidden_dimension, 3 * hidden_dimension)
        self.output_projection = nn.Linear(hidden_dimension, hidden_dimension)
        self.attention_norm = nn.LayerNorm(hidden_dimension)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dimension, feedforward_multiplier * hidden_dimension),
            nn.SiLU(),
            nn.Linear(feedforward_multiplier * hidden_dimension, hidden_dimension),
        )
        self.feedforward_norm = nn.LayerNorm(hidden_dimension)

    def forward(
        self,
        module_features: torch.Tensor,
        attention_bias: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, number_of_nodes, _hidden = module_features.shape
        qkv = self.query_key_value(module_features)
        queries, keys, values = qkv.chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch_size,
                number_of_nodes,
                self.number_of_heads,
                self.head_dimension,
            ).transpose(1, 2)

        queries = split_heads(queries)
        keys = split_heads(keys)
        values = split_heads(values)

        scores = torch.matmul(queries, keys.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dimension)
        scores = scores + attention_bias.unsqueeze(0)
        weights = torch.softmax(scores, dim=-1)
        attended = torch.matmul(weights, values)
        attended = attended.transpose(1, 2).reshape(
            batch_size,
            number_of_nodes,
            self.hidden_dimension,
        )

        module_features = self.attention_norm(
            module_features + self.output_projection(attended)
        )
        feedforward_update = self.feedforward(module_features)
        return self.feedforward_norm(module_features + feedforward_update)


class AttentionMorphologyEncoder(nn.Module):
    """Transformer-style attention over trunk and joint modules."""

    def __init__(
        self,
        observation_dimension: int = len(OBSERVATION_FEATURES),
        embedding_dimension: int = 32,
        hidden_dimension: int = 64,
        number_of_layers: int = 2,
        number_of_heads: int = 4,
        max_hops: int = 4,
    ) -> None:
        super().__init__()
        if number_of_layers < 1:
            raise ValueError("number_of_layers must be at least one")

        self.observation_dimension = observation_dimension
        self.embedding_dimension = embedding_dimension
        self.number_of_nodes = len(NODE_NAMES)
        self.input_projection = nn.Linear(observation_dimension, hidden_dimension)

        joint_type_to_id = {"HAA": 1, "HFE": 2, "KFE": 3}
        node_type_ids = torch.tensor(
            [0, *(joint_type_to_id[joint_type] for joint_type in JOINT_TYPES)],
            dtype=torch.long,
        )
        self.register_buffer("node_type_ids", node_type_ids)
        self.node_type_embedding = nn.Embedding(4, hidden_dimension)
        self.module_embedding = nn.Embedding(self.number_of_nodes, hidden_dimension)
        self.trunk_token = nn.Parameter(torch.zeros(hidden_dimension))

        self.register_buffer("hop_indices", build_morphology_hop_indices(max_hops))
        self.register_buffer(
            "module_ids",
            torch.arange(self.number_of_nodes, dtype=torch.long),
            persistent=False,
        )
        self.hop_bias = nn.Embedding(max_hops + 1, number_of_heads)
        self.layers = nn.ModuleList(
            MorphologyAttentionLayer(hidden_dimension, number_of_heads)
            for _ in range(number_of_layers)
        )
        self.output_projection = nn.Linear(hidden_dimension, embedding_dimension)

        nn.init.normal_(self.trunk_token, mean=0.0, std=0.02)
        nn.init.zeros_(self.hop_bias.weight)

    def _attention_bias(self) -> torch.Tensor:
        # embedding shape is [nodes, nodes, heads]; attention expects heads first.
        return self.hop_bias(self.hop_indices).permute(2, 0, 1)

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
        module_features = torch.cat((trunk_features, joint_features), dim=-2)

        module_features = (
            module_features
            + self.node_type_embedding(self.node_type_ids)
            + self.module_embedding(self.module_ids)
        )

        batch_shape = module_features.shape[:-2]
        hidden = module_features.shape[-1]
        flat_features = module_features.reshape(-1, self.number_of_nodes, hidden)
        attention_bias = self._attention_bias()
        for layer in self.layers:
            flat_features = layer(flat_features, attention_bias)

        module_features = flat_features.reshape(
            *batch_shape,
            self.number_of_nodes,
            hidden,
        )
        joint_embeddings = module_features[..., 1:, :]
        return self.output_projection(joint_embeddings)


class AttentionMorphologyPolicy(SharedJointTypePolicy):
    """Shared joint-type actors with the attention-over-modules encoder."""

    def __init__(
        self,
        observation_dimension: int = len(OBSERVATION_FEATURES),
        embedding_dimension: int = 32,
        hidden_dimension: int = 64,
        number_of_layers: int = 2,
        number_of_heads: int = 4,
        actor_hidden_dimension: int = 32,
    ) -> None:
        encoder = AttentionMorphologyEncoder(
            observation_dimension=observation_dimension,
            embedding_dimension=embedding_dimension,
            hidden_dimension=hidden_dimension,
            number_of_layers=number_of_layers,
            number_of_heads=number_of_heads,
        )
        super().__init__(
            observation_dimension=observation_dimension,
            embedding_dimension=embedding_dimension,
            actor_hidden_dimension=actor_hidden_dimension,
            encoder=encoder,
        )


__all__ = [
    "AttentionMorphologyEncoder",
    "AttentionMorphologyPolicy",
    "MorphologyAttentionLayer",
    "build_morphology_hop_indices",
]
