"""Canonical joint ordering and actuator-type parameter-sharing policy.

The independent per-joint encoder is the baseline. Pairwise, Hodge, attention,
and equivariant encoders implement the same tensor contract, so comparisons can
replace only the information-sharing mechanism.
"""

from collections.abc import Sequence

import torch
from torch import nn


LEGS = ("FL", "FR", "RL", "RR")
JOINT_PARTS = ("hip", "thigh", "calf")
PART_TO_TYPE = {
    "hip": "HAA",
    "thigh": "HFE",
    "calf": "KFE",
}

JOINT_NAMES = tuple(
    f"{leg}_{part}_joint"
    for leg in LEGS
    for part in JOINT_PARTS
)
JOINT_TYPES = tuple(
    PART_TO_TYPE[part]
    for _leg in LEGS
    for part in JOINT_PARTS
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
)


class JointObservationEncoder(nn.Module):
    """Encode each joint independently under the common policy contract."""

    def __init__(
        self,
        observation_dimension: int,
        embedding_dimension: int,
        hidden_dimension: int = 64,
    ) -> None:
        super().__init__()
        self.observation_dimension = observation_dimension
        self.embedding_dimension = embedding_dimension
        self.network = nn.Sequential(
            nn.Linear(observation_dimension, hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension, embedding_dimension),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network(observations)


class JointActorHead(nn.Module):
    """Maps one joint embedding to one normalized action."""

    def __init__(
        self,
        embedding_dimension: int,
        hidden_dimension: int = 32,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dimension, hidden_dimension),
            nn.Tanh(),
            nn.Linear(hidden_dimension, 1),
            nn.Tanh(),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.network(embeddings)


class SharedJointTypePolicy(nn.Module):
    """Routes joint embeddings through one shared actor per joint type."""

    def __init__(
        self,
        observation_dimension: int = len(OBSERVATION_FEATURES),
        embedding_dimension: int = 32,
        encoder_hidden_dimension: int = 64,
        actor_hidden_dimension: int = 32,
        joint_names: Sequence[str] = JOINT_NAMES,
        joint_types: Sequence[str] = JOINT_TYPES,
        encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()

        if len(joint_names) != len(joint_types):
            raise ValueError("joint_names and joint_types must have equal length")
        if not joint_names:
            raise ValueError("at least one joint is required")

        self.observation_dimension = observation_dimension
        self.embedding_dimension = embedding_dimension
        self.joint_names = tuple(joint_names)
        self.joint_types = tuple(joint_types)
        self.joint_name_to_index = {
            name: index for index, name in enumerate(self.joint_names)
        }

        self.encoder = encoder or JointObservationEncoder(
            observation_dimension=observation_dimension,
            embedding_dimension=embedding_dimension,
            hidden_dimension=encoder_hidden_dimension,
        )

        unique_joint_types = tuple(dict.fromkeys(self.joint_types))
        self.actor_heads = nn.ModuleDict(
            {
                joint_type: JointActorHead(
                    embedding_dimension=embedding_dimension,
                    hidden_dimension=actor_hidden_dimension,
                )
                for joint_type in unique_joint_types
            }
        )

        self._type_indices: dict[str, tuple[int, ...]] = {
            joint_type: tuple(
                index
                for index, candidate_type in enumerate(self.joint_types)
                if candidate_type == joint_type
            )
            for joint_type in unique_joint_types
        }
        self._type_index_buffer_names = {
            joint_type: f"_type_indices_{joint_type}"
            for joint_type in unique_joint_types
        }
        for joint_type, indices in self._type_indices.items():
            self.register_buffer(
                self._type_index_buffer_names[joint_type],
                torch.tensor(indices, dtype=torch.long),
                persistent=False,
            )

    @property
    def number_of_joints(self) -> int:
        return len(self.joint_names)

    def actor_for_joint(self, joint_name: str) -> JointActorHead:
        index = self.joint_name_to_index[joint_name]
        joint_type = self.joint_types[index]
        return self.actor_heads[joint_type]

    def encode(self, observations: torch.Tensor) -> torch.Tensor:
        self._validate_observations(observations)
        embeddings = self.encoder(observations)
        expected_shape = (*observations.shape[:-1], self.embedding_dimension)
        if embeddings.shape != expected_shape:
            raise ValueError(
                "encoder returned shape "
                f"{tuple(embeddings.shape)}; expected {expected_shape}"
            )
        return embeddings

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        embeddings = self.encode(observations)
        actions = torch.empty(
            *embeddings.shape[:-1],
            1,
            device=embeddings.device,
            dtype=embeddings.dtype,
        )

        for joint_type in self._type_indices:
            index_tensor = getattr(
                self,
                self._type_index_buffer_names[joint_type],
            )
            type_embeddings = embeddings.index_select(-2, index_tensor)
            type_actions = self.actor_heads[joint_type](type_embeddings)
            actions.index_copy_(-2, index_tensor, type_actions)

        return actions.squeeze(-1)

    def routing_table(self) -> tuple[tuple[str, str], ...]:
        return tuple(zip(self.joint_names, self.joint_types))

    def _validate_observations(self, observations: torch.Tensor) -> None:
        if observations.ndim < 2:
            raise ValueError(
                "observations must have shape (..., number_of_joints, "
                "observation_dimension)"
            )
        if observations.shape[-2] != self.number_of_joints:
            raise ValueError(
                f"expected {self.number_of_joints} joints, "
                f"received {observations.shape[-2]}"
            )
        if observations.shape[-1] != self.observation_dimension:
            raise ValueError(
                f"expected observation dimension {self.observation_dimension}, "
                f"received {observations.shape[-1]}"
            )


def create_fake_observations(
    batch_size: int = 4,
    observation_dimension: int = len(OBSERVATION_FEATURES),
    seed: int = 7,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(
        batch_size,
        len(JOINT_NAMES),
        observation_dimension,
        generator=generator,
    )
