"""Symmetry-equivariant Hodge encoder and policy.

The implementation uses a group-averaged wrapper around
``HigherOrderMorphologyEncoder``. For every quadruped foot symmetry, it encodes
the permuted observation, maps the embedding back to the original joint order,
and averages the aligned embeddings. This Reynolds-style construction gives an
exact equivariance guarantee for the finite symmetry group covered by
``holo.morphology.symmetry`` while preserving the same encoder API.
"""

from __future__ import annotations

import torch
from torch import nn

from holo.encoders.hodge import HigherOrderMorphologyEncoder
from holo.morphology.symmetry import QUADRUPED_SYMMETRIES, SymmetryOperation
from holo.policies.joint_type_policy import (
    JOINT_NAMES,
    JOINT_TYPES,
    SharedJointTypePolicy,
)


def joint_permutation(operation: SymmetryOperation) -> tuple[int, ...]:
    """Return source indices for an operation acting on policy joint order."""
    name_to_index = {name: index for index, name in enumerate(JOINT_NAMES)}
    source_for_target = [0 for _ in JOINT_NAMES]
    for source_index, joint_name in enumerate(JOINT_NAMES):
        leg, part, _suffix = joint_name.split("_", maxsplit=2)
        mapped_name = f"{operation.apply_foot(leg)}_{part}_joint"
        target_index = name_to_index[mapped_name]
        source_for_target[target_index] = source_index
    return tuple(source_for_target)


def inverse_permutation(permutation: tuple[int, ...]) -> tuple[int, ...]:
    inverse = [0 for _ in permutation]
    for target_index, source_index in enumerate(permutation):
        inverse[source_index] = target_index
    return tuple(inverse)


def permute_joint_tensor(
    values: torch.Tensor,
    operation: SymmetryOperation,
) -> torch.Tensor:
    """Apply a foot symmetry to a tensor with joints on the second-last axis."""
    index = torch.tensor(
        joint_permutation(operation),
        dtype=torch.long,
        device=values.device,
    )
    return values.index_select(-2, index)


def inverse_permute_joint_tensor(
    values: torch.Tensor,
    operation: SymmetryOperation,
) -> torch.Tensor:
    """Undo ``permute_joint_tensor`` for tensors in the same joint order."""
    index = torch.tensor(
        inverse_permutation(joint_permutation(operation)),
        dtype=torch.long,
        device=values.device,
    )
    return values.index_select(-2, index)


def _joint_coordinate_signs(
    operation: SymmetryOperation,
    device,
    dtype,
) -> torch.Tensor:
    """Return the physical coordinate orientation of each policy joint.

    The sign belongs to a joint type, not to an observation column: a sagittal
    reflection reverses HAA, a transverse reflection reverses HFE/KFE, and a
    180-degree yaw reverses both.  Keeping this rule here makes proprioception
    and normalized position-offset actions use the same representation.
    """
    flipped_types = {
        "identity": frozenset(),
        "left_right": frozenset({"HAA"}),
        "fore_aft": frozenset({"HFE", "KFE"}),
        "diagonal": frozenset({"HAA", "HFE", "KFE"}),
    }[operation.name]
    return torch.tensor(
        [-1.0 if joint_type in flipped_types else 1.0 for joint_type in JOINT_TYPES],
        device=device,
        dtype=dtype,
    )


def _reflection_feature_signs(
    operation: SymmetryOperation,
    width: int,
    device,
    dtype,
) -> torch.Tensor:
    """Return the per-row signed representation for 21-column joint frames.

    Proprioceptive q, qd, and previous-action fields have a physical sign that
    depends on the row's joint type.  The remaining signed fields describe the
    shared body frame and therefore retain a broadcast per-column sign.
    """
    signs = torch.ones((len(JOINT_NAMES), width), device=device, dtype=dtype)
    if width % 21 != 0:
        return signs
    frame_signs = torch.ones(21, device=device, dtype=dtype)
    if operation.name == "left_right":
        # vy/yaw command; body vy; gyro axial components; accel/gravity polar y.
        frame_signs[[4, 5, 7, 9, 11, 13, 16]] = -1.0
    elif operation.name == "fore_aft":
        # vx command/body velocity, yaw, axial gyro y/z, polar accel/gravity x.
        frame_signs[[3, 5, 6, 10, 11, 12, 15]] = -1.0
    elif operation.name == "diagonal":
        frame_signs[[3, 4, 6, 7, 9, 10, 12, 13, 15, 16]] = -1.0
    signs *= frame_signs.repeat(width // 21).unsqueeze(0)
    proprioceptive_columns = torch.tensor(
        [frame_offset + column for frame_offset in range(0, width, 21) for column in (0, 1, 2)],
        device=device,
        dtype=torch.long,
    )
    signs[:, proprioceptive_columns] *= _joint_coordinate_signs(
        operation, device, dtype
    ).unsqueeze(-1)
    return signs


def transform_joint_observations(values: torch.Tensor, operation: SymmetryOperation) -> torch.Tensor:
    """Apply joint permutation and physical signed observation representation."""
    permuted = permute_joint_tensor(values, operation)
    return permuted * _reflection_feature_signs(operation, values.shape[-1], values.device, values.dtype)


def transform_joint_actions(values: torch.Tensor, operation: SymmetryOperation) -> torch.Tensor:
    """Apply the physical signed joint action representation."""
    transformed = permute_joint_tensor(values.unsqueeze(-1), operation).squeeze(-1)
    return transformed * _joint_coordinate_signs(operation, values.device, values.dtype)


class EquivariantHigherOrderMorphologyEncoder(nn.Module):
    """Group-averaged Hodge encoder equivariant to quadruped foot symmetries.

    This encoder-level average is permutation-only; exact physical equivariance
    under signed joint coordinates is supplied by
    ``EquivariantHigherOrderMorphologyPolicy``.
    """

    def __init__(
        self,
        observation_dimension: int = 12,
        embedding_dimension: int = 32,
        hidden_dimension: int = 64,
        number_of_layers: int = 2,
        use_faces: bool = True,
        operations: tuple[SymmetryOperation, ...] = QUADRUPED_SYMMETRIES,
    ) -> None:
        super().__init__()
        if not operations:
            raise ValueError("at least one symmetry operation is required")

        self.observation_dimension = observation_dimension
        self.embedding_dimension = embedding_dimension
        self.operations = tuple(operations)
        permutation_indices = [
            joint_permutation(operation)
            for operation in self.operations
        ]
        self.register_buffer(
            "permutation_indices",
            torch.tensor(permutation_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "inverse_permutation_indices",
            torch.tensor(
                [
                    inverse_permutation(permutation)
                    for permutation in permutation_indices
                ],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.base_encoder = HigherOrderMorphologyEncoder(
            observation_dimension=observation_dimension,
            embedding_dimension=embedding_dimension,
            hidden_dimension=hidden_dimension,
            number_of_layers=number_of_layers,
            use_faces=use_faces,
        )

    def forward(self, joint_observations: torch.Tensor) -> torch.Tensor:
        aligned_embeddings = []
        for permutation, inverse in zip(
            self.permutation_indices,
            self.inverse_permutation_indices,
        ):
            transformed_observations = joint_observations.index_select(
                -2,
                permutation,
            )
            transformed_embeddings = self.base_encoder(transformed_observations)
            aligned_embeddings.append(
                transformed_embeddings.index_select(-2, inverse)
            )
        return torch.stack(aligned_embeddings, dim=0).mean(dim=0)


class EquivariantHigherOrderMorphologyPolicy(SharedJointTypePolicy):
    """Shared joint-type policy using the equivariant Hodge encoder."""

    def __init__(
        self,
        observation_dimension: int = 12,
        embedding_dimension: int = 32,
        hidden_dimension: int = 64,
        number_of_layers: int = 2,
        actor_hidden_dimension: int = 32,
        use_faces: bool = True,
    ) -> None:
        encoder = EquivariantHigherOrderMorphologyEncoder(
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

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Reynolds-average the complete signed actor, not encoder rows alone."""
        actions = []
        for operation in QUADRUPED_SYMMETRIES:
            transformed = transform_joint_observations(observations, operation)
            transformed_action = super().forward(transformed)
            # Every current quadruped operation is self-inverse; applying the
            # same representation maps output coordinates back to the source.
            actions.append(transform_joint_actions(transformed_action, operation))
        return torch.stack(actions, dim=0).mean(dim=0)


__all__ = [
    "EquivariantHigherOrderMorphologyEncoder",
    "EquivariantHigherOrderMorphologyPolicy",
    "inverse_permute_joint_tensor",
    "joint_permutation",
    "permute_joint_tensor",
    "transform_joint_actions",
    "transform_joint_observations",
]
