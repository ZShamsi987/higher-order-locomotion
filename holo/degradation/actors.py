"""The five parameter-matched actor architectures compared in the degradation study.

All five map the same 48-dimensional observation to 12 normalised position
offsets and share the critic, reward, randomisation, optimiser, and step budget;
only the routing of information across the body differs. MLP-C is a centralised
MLP with no morphology. MLP-D is a shared per-joint MLP with no inter-joint
messages, which separates factorisation from communication. GCN adds pairwise
graph convolution. Hodge-L propagates over nodes and edges (ranks 0-1) and
Hodge-F adds faces (ranks 0-2), so the Hodge-L/Hodge-F gap isolates rank-2 cells
with the propagation scheme held fixed. :func:`match_hidden_dimension` picks each
width so the trainable counts land near a shared target.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from holo.degradation.features import (
    JOINT_FEATURE_DIMENSION,
    OBSERVATION_DIMENSION,
    build_joint_features,
)
from holo.degradation.go1_complex import (
    NUMBER_OF_JOINTS,
    build_go1_cell_complex,
)
from holo.degradation.propagation import HodgeOperators, MultiRankHodgeLayer

# The action distribution is a tanh-squashed Gaussian per joint. Standard
# deviation is produced in log space and clamped, because an unclamped sigma can
# collapse to zero early in training and produce infinite log-probabilities.
LOG_STANDARD_DEVIATION_MINIMUM = -5.0
LOG_STANDARD_DEVIATION_MAXIMUM = 2.0

DEFAULT_PROPAGATION_LAYERS = 4
DEFAULT_HIDDEN_DIMENSION = 128


@dataclass
class ActorConfiguration:
    """Shared hyper-parameters. Held identical across architectures by default."""

    hidden_dimension: int = DEFAULT_HIDDEN_DIMENSION
    propagation_layers: int = DEFAULT_PROPAGATION_LAYERS
    normalize_laplacians: bool = True
    # Populated at construction with the realised parameter count so the value
    # travels with any serialised configuration.
    realised_parameter_count: int = field(default=0)


class JointActionDecoder(nn.Module):
    """Two-layer decoder applied independently to each joint embedding.

    Weights are shared across joints, so the per-joint actors are factorised
    rather than twelve separate heads. The static identity descriptors in the
    input features are required for the same reason: without them a shared
    decoder could not tell joints apart.
    """

    def __init__(self, hidden_dimension: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.SiLU(),
            # Two outputs per joint: the action mean and its log standard deviation.
            nn.Linear(hidden_dimension, 2),
        )

    def forward(self, joint_embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        decoded = self.network(joint_embeddings)  # (batch, joints, 2)
        mean = decoded[..., 0]
        log_standard_deviation = decoded[..., 1].clamp(
            LOG_STANDARD_DEVIATION_MINIMUM, LOG_STANDARD_DEVIATION_MAXIMUM
        )
        return mean, log_standard_deviation


class BaseActor(nn.Module):
    """Common interface: observation in, per-joint action distribution out."""

    architecture_name: str = "base"

    def distribution_parameters(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.distribution_parameters(observation)

    def act(self, observation: torch.Tensor, *, deterministic: bool = False) -> torch.Tensor:
        """Sample (or take the mode of) the tanh-squashed Gaussian policy.

        ``deterministic=True`` is used for evaluation rollouts, where sampling
        noise would otherwise inflate the variance of every reported metric.
        """
        mean, log_standard_deviation = self.distribution_parameters(observation)
        if deterministic:
            return torch.tanh(mean)
        noise = torch.randn_like(mean)
        return torch.tanh(mean + noise * log_standard_deviation.exp())

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CentralisedMultiLayerPerceptronActor(BaseActor):
    """MLP-C: one network from the flat 48-vector to all twelve actions.

    Sees no morphology: joint identity is implicit in vector position. This is
    the unstructured control condition.
    """

    architecture_name = "MLP-C"

    def __init__(self, configuration: ActorConfiguration | None = None) -> None:
        super().__init__()
        self.configuration = configuration or ActorConfiguration()
        width = self.configuration.hidden_dimension
        self.network = nn.Sequential(
            nn.Linear(OBSERVATION_DIMENSION, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            # Two parameters per joint: mean and log standard deviation.
            nn.Linear(width, NUMBER_OF_JOINTS * 2),
        )

    def distribution_parameters(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batched = observation.unsqueeze(0) if observation.dim() == 1 else observation
        decoded = self.network(batched).view(-1, NUMBER_OF_JOINTS, 2)
        mean = decoded[..., 0]
        log_standard_deviation = decoded[..., 1].clamp(
            LOG_STANDARD_DEVIATION_MINIMUM, LOG_STANDARD_DEVIATION_MAXIMUM
        )
        if observation.dim() == 1:
            return mean.squeeze(0), log_standard_deviation.squeeze(0)
        return mean, log_standard_deviation


class DecentralisedMultiLayerPerceptronActor(BaseActor):
    """MLP-D: shared per-joint MLP with no communication between joints.

    Every joint is processed by the same weights from its own 20-dimensional
    feature row. Because there is no message passing, a joint cannot observe what
    any other joint is doing beyond the shared base state. It separates having a
    per-joint view from being able to coordinate.
    """

    architecture_name = "MLP-D"

    def __init__(self, configuration: ActorConfiguration | None = None) -> None:
        super().__init__()
        self.configuration = configuration or ActorConfiguration()
        width = self.configuration.hidden_dimension
        self.encoder = nn.Sequential(
            nn.Linear(JOINT_FEATURE_DIMENSION, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.decoder = JointActionDecoder(width)

    def distribution_parameters(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        joint_features = build_joint_features(observation)
        was_unbatched = joint_features.dim() == 2
        if was_unbatched:
            joint_features = joint_features.unsqueeze(0)
        embeddings = self.encoder(joint_features)
        mean, log_standard_deviation = self.decoder(embeddings)
        if was_unbatched:
            return mean.squeeze(0), log_standard_deviation.squeeze(0)
        return mean, log_standard_deviation


class GraphConvolutionalActor(BaseActor):
    """GCN: two-layer graph convolution over the joint adjacency.

    Uses the symmetrically normalised adjacency with self-loops, the standard
    formulation. Communication is strictly pairwise: a joint aggregates from the
    joints it shares an edge with, and higher-order cells play no role. This is
    the standard morphology-graph baseline.
    """

    architecture_name = "GCN"

    def __init__(self, configuration: ActorConfiguration | None = None) -> None:
        super().__init__()
        self.configuration = configuration or ActorConfiguration()
        width = self.configuration.hidden_dimension

        complex_ = build_go1_cell_complex()
        adjacency = self._normalised_adjacency(complex_.boundary_1)
        # Registered as a buffer: fixed topology, moves with .to(device), and is
        # excluded from the optimiser.
        self.register_buffer("adjacency", torch.from_numpy(adjacency))

        self.input_projection = nn.Linear(JOINT_FEATURE_DIMENSION, width)
        self.convolution_1 = nn.Linear(width, width)
        self.convolution_2 = nn.Linear(width, width)
        self.decoder = JointActionDecoder(width)

    @staticmethod
    def _normalised_adjacency(boundary_1: np.ndarray) -> np.ndarray:
        """Return ``D^-1/2 (A + I) D^-1/2`` for the graph implied by ``B1``.

        ``|B1| @ |B1|^T`` counts, for each node pair, the edges joining them; its
        off-diagonal support is exactly the adjacency. Self-loops are added so a
        joint retains its own state, then the symmetric normalisation keeps the
        operator's spectrum bounded so two layers cannot blow up.
        """
        incidence_magnitude = np.abs(np.asarray(boundary_1, dtype=np.float64))
        connectivity = incidence_magnitude @ incidence_magnitude.T
        np.fill_diagonal(connectivity, 0.0)
        adjacency = (connectivity > 0).astype(np.float64)
        adjacency = adjacency + np.eye(adjacency.shape[0])
        degree = adjacency.sum(axis=1)
        inverse_root_degree = np.diag(1.0 / np.sqrt(degree))
        return (inverse_root_degree @ adjacency @ inverse_root_degree).astype(np.float32)

    def distribution_parameters(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        joint_features = build_joint_features(observation)
        was_unbatched = joint_features.dim() == 2
        if was_unbatched:
            joint_features = joint_features.unsqueeze(0)

        state = torch.nn.functional.silu(self.input_projection(joint_features))
        # Each layer: aggregate over neighbours, then transform.
        aggregated = torch.einsum("ij,bjd->bid", self.adjacency, state)
        state = torch.nn.functional.silu(self.convolution_1(aggregated))
        aggregated = torch.einsum("ij,bjd->bid", self.adjacency, state)
        state = torch.nn.functional.silu(self.convolution_2(aggregated))

        mean, log_standard_deviation = self.decoder(state)
        if was_unbatched:
            return mean.squeeze(0), log_standard_deviation.squeeze(0)
        return mean, log_standard_deviation


class MultiRankHodgeActor(BaseActor):
    """Hodge-L and Hodge-F: multi-rank propagation over the cell complex.

    ``use_faces`` selects between them and is the only difference, so the two
    arms cannot diverge through separate edits.

    State initialisation
    --------------------
    * Nodes are projected directly from their joint feature rows.
    * Edges are formed from their two incident joint embeddings. The oriented
      difference ``head - tail`` is used alongside the sum, so an edge can
      represent a relative configuration (how much the knee is flexed relative
      to the hip) and not only an average.
    * Faces are initialised from the oriented boundary aggregate ``B_2^T H_1``,
      a summary of the cycle that bounds each face.
    """

    def __init__(
        self,
        configuration: ActorConfiguration | None = None,
        *,
        use_faces: bool = True,
    ) -> None:
        super().__init__()
        self.configuration = configuration or ActorConfiguration()
        self.use_faces = bool(use_faces)
        self.architecture_name = "Hodge-F" if use_faces else "Hodge-L"

        width = self.configuration.hidden_dimension
        complex_ = build_go1_cell_complex()
        operators = HodgeOperators.from_incidence(
            complex_.boundary_1,
            complex_.boundary_2,
            normalize_laplacians=self.configuration.normalize_laplacians,
        )
        # Buffers rather than parameters: topology is given, not learned.
        self.register_buffer("boundary_1", operators.boundary_1)
        self.register_buffer("boundary_2", operators.boundary_2)
        self.register_buffer("laplacian_0", operators.laplacian_0)
        self.register_buffer("laplacian_1", operators.laplacian_1)
        self.register_buffer("laplacian_2", operators.laplacian_2)

        # Faces reach the decoded rank only through an edge update, so a face
        # actor needs at least two propagation layers. With one layer no edge
        # update happens and `face_projection` (17.5 % of the actor at width 32)
        # gets exactly zero gradient. That is dead capacity in a capacity-matched
        # arm, the same problem the live-rank schedule prevents.
        if use_faces and int(self.configuration.propagation_layers) < 2:
            raise ValueError(
                "a face actor needs at least two propagation layers: with "
                f"{self.configuration.propagation_layers} no layer updates rank 1, "
                "so face state never reaches the decoded rank and face_projection "
                "would be dead capacity in a capacity-matched comparison"
            )

        self.node_projection = nn.Linear(JOINT_FEATURE_DIMENSION, width)
        # Edge init consumes [sum, oriented difference] of its endpoint embeddings.
        self.edge_projection = nn.Linear(2 * width, width)
        self.face_projection = nn.Linear(width, width) if use_faces else None

        schedule = self._live_rank_schedule(
            self.configuration.propagation_layers, use_faces=use_faces
        )
        self.layers = nn.ModuleList(
            MultiRankHodgeLayer(width, use_faces=use_faces, live_ranks=live_ranks)
            for live_ranks in schedule
        )
        self.decoder = JointActionDecoder(width)

    @staticmethod
    def _live_rank_schedule(
        layer_count: int, *, use_faces: bool
    ) -> tuple[tuple[int, ...], ...]:
        """Which ranks each layer must actually update.

        Only rank-0 states are decoded into actions, so a rank's update in a
        given layer is worth computing only if some path carries it to rank 0 by
        the output. Working backwards from the readout:

        * the final layer needs only rank 0, since its edge and face updates
          cannot reach the output;
        * the penultimate layer needs ranks 0 and 1, because the final layer's
          node update reads edges but not faces;
        * every earlier layer needs all available ranks.

        Unreachable updates would receive exactly zero gradient, padding one
        arm's parameter count with weights that can never learn and breaking
        the capacity matching. ``tests/test_degradation_study.py`` asserts that
        every trainable parameter receives a gradient.
        """
        available = (0, 1, 2) if use_faces else (0, 1)
        schedule: list[tuple[int, ...]] = []
        for layer_index in range(layer_count):
            layers_remaining_after = layer_count - 1 - layer_index
            # A rank r is live if it can reach rank 0 within the remaining layers:
            # each subsequent layer moves information down at most one rank.
            live = tuple(rank for rank in available if rank <= layers_remaining_after)
            # Rank 0 is always live because it is the decoded rank.
            if 0 not in live:
                live = (0,) + live
            schedule.append(live)
        return tuple(schedule)

    def _operators(self) -> HodgeOperators:
        """Re-wrap the registered buffers so layers get a typed handle."""
        return HodgeOperators(
            boundary_1=self.boundary_1,
            boundary_2=self.boundary_2,
            laplacian_0=self.laplacian_0,
            laplacian_1=self.laplacian_1,
            laplacian_2=self.laplacian_2,
        )

    def _initialise_states(
        self, joint_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        node_state = self.node_projection(joint_features)  # (batch, 12, d)

        # Split B1 into its negative (tail) and positive (head) parts so the two
        # endpoints of each edge can be gathered separately.
        tail_selector = (self.boundary_1 < 0).to(node_state.dtype)  # (12, 16)
        head_selector = (self.boundary_1 > 0).to(node_state.dtype)
        tail_embedding = torch.einsum("ne,bnd->bed", tail_selector, node_state)
        head_embedding = torch.einsum("ne,bnd->bed", head_selector, node_state)
        edge_state = self.edge_projection(
            torch.cat((head_embedding + tail_embedding, head_embedding - tail_embedding), dim=-1)
        )

        face_state = None
        if self.use_faces:
            assert self.face_projection is not None
            boundary_aggregate = torch.einsum("fe,bed->bfd", self.boundary_2.T, edge_state)
            face_state = self.face_projection(boundary_aggregate)
        return node_state, edge_state, face_state

    def distribution_parameters(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        joint_features = build_joint_features(observation)
        was_unbatched = joint_features.dim() == 2
        if was_unbatched:
            joint_features = joint_features.unsqueeze(0)

        node_state, edge_state, face_state = self._initialise_states(joint_features)
        operators = self._operators()
        for layer in self.layers:
            node_state, edge_state, face_state = layer(
                node_state, edge_state, face_state, operators
            )

        # Only rank-0 states are decoded: actions live on joints.
        mean, log_standard_deviation = self.decoder(node_state)
        if was_unbatched:
            return mean.squeeze(0), log_standard_deviation.squeeze(0)
        return mean, log_standard_deviation

    def mixing_report(self) -> list[dict[int, float]]:
        """Per-layer ``alpha`` values, for checking cross-rank use after training."""
        return [layer.mixing_coefficients() for layer in self.layers]


class PrivilegedCritic(nn.Module):
    """Value network over the privileged simulator observation.

    A plain MLP, identical across all five actors, so differences between arms
    come from the actor architecture; a structured critic would confound that.
    """

    def __init__(self, privileged_dimension: int = 123, hidden_dimension: int = 256) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(privileged_dimension, hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, 1),
        )

    def forward(self, privileged_observation: torch.Tensor) -> torch.Tensor:
        return self.network(privileged_observation).squeeze(-1)


# ---------------------------------------------------------------------------
# Construction and capacity matching
# ---------------------------------------------------------------------------

ACTOR_REGISTRY = {
    "MLP-C": lambda configuration: CentralisedMultiLayerPerceptronActor(configuration),
    "MLP-D": lambda configuration: DecentralisedMultiLayerPerceptronActor(configuration),
    "GCN": lambda configuration: GraphConvolutionalActor(configuration),
    "Hodge-L": lambda configuration: MultiRankHodgeActor(configuration, use_faces=False),
    "Hodge-F": lambda configuration: MultiRankHodgeActor(configuration, use_faces=True),
}


def build_actor(name: str, configuration: ActorConfiguration | None = None) -> BaseActor:
    """Instantiate an actor by name and record its realised parameter count."""
    if name not in ACTOR_REGISTRY:
        raise ValueError(
            f"unknown architecture {name!r}; expected one of {sorted(ACTOR_REGISTRY)}"
        )
    resolved = configuration or ActorConfiguration()
    actor = ACTOR_REGISTRY[name](resolved)
    resolved.realised_parameter_count = actor.trainable_parameter_count()
    return actor


def match_hidden_dimension(
    name: str,
    target_parameter_count: int,
    *,
    search_range: range | None = None,
    propagation_layers: int = DEFAULT_PROPAGATION_LAYERS,
) -> tuple[int, int]:
    """Find the hidden width bringing ``name`` closest to a target capacity.

    Returns ``(hidden_dimension, realised_parameter_count)``.

    Parameter count is monotonically increasing in width but not smooth, so this
    is an exhaustive scan rather than a solve. Each trial builds a small module
    and counts tensors, and the scan runs once at configuration time, never in a
    training loop. The realised count is returned so results can report what the
    search landed on rather than the target.
    """
    candidate_widths = search_range or range(16, 513, 4)
    best_width = None
    best_count = None
    best_error = None
    for width in candidate_widths:
        configuration = ActorConfiguration(
            hidden_dimension=width, propagation_layers=propagation_layers
        )
        count = ACTOR_REGISTRY[name](configuration).trainable_parameter_count()
        error = abs(count - target_parameter_count)
        if best_error is None or error < best_error:
            best_width, best_count, best_error = width, count, error
    assert best_width is not None and best_count is not None
    return best_width, best_count


def build_matched_actor_suite(
    target_parameter_count: int = 260_000,
    *,
    propagation_layers: int = DEFAULT_PROPAGATION_LAYERS,
) -> dict[str, tuple[BaseActor, int]]:
    """Build all five actors at approximately equal capacity.

    Returns a mapping ``name -> (actor, realised_parameter_count)``. The realised
    counts are close but not identical, so report them with any results.
    """
    suite: dict[str, tuple[BaseActor, int]] = {}
    for name in ACTOR_REGISTRY:
        width, _ = match_hidden_dimension(
            name, target_parameter_count, propagation_layers=propagation_layers
        )
        configuration = ActorConfiguration(
            hidden_dimension=width, propagation_layers=propagation_layers
        )
        actor = build_actor(name, configuration)
        suite[name] = (actor, actor.trainable_parameter_count())
    return suite


__all__ = [
    "ACTOR_REGISTRY",
    "ActorConfiguration",
    "BaseActor",
    "CentralisedMultiLayerPerceptronActor",
    "DecentralisedMultiLayerPerceptronActor",
    "GraphConvolutionalActor",
    "JointActionDecoder",
    "MultiRankHodgeActor",
    "PrivilegedCritic",
    "build_actor",
    "build_matched_actor_suite",
    "match_hidden_dimension",
]
