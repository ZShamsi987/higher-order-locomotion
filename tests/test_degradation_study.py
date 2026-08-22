"""Tests for the actuator-degradation study in ``holo.degradation``.

These cover the properties that, if broken, would make results silently wrong
rather than loudly failing: the chain-complex identity, observation-to-feature
alignment, ablation containment, and the disjointness of the fault split.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from holo.degradation.actors import (  # noqa: E402
    ActorConfiguration,
    PrivilegedCritic,
    build_actor,
    build_matched_actor_suite,
)
from holo.degradation.faults import (  # noqa: E402
    ALL_ACTUATOR_PAIRS,
    NUMBER_OF_PAIRS,
    apply_torque_scaling,
    build_degradation_split,
    enumerate_evaluation_conditions,
    sample_training_degradation,
)
from holo.degradation.features import (  # noqa: E402
    JOINT_FEATURE_DIMENSION,
    OBSERVATION_DIMENSION,
    build_joint_features,
)
from holo.degradation.go1_complex import (  # noqa: E402
    NUMBER_OF_JOINTS,
    build_go1_cell_complex,
    joint_index,
    joint_name,
)
from holo.degradation.regimes import (  # noqa: E402
    Regime,
    RolloutOutcome,
    paired_seed_differences,
    summarise_regime_cell,
)

ARCHITECTURES = ("MLP-C", "MLP-D", "GCN", "Hodge-L", "Hodge-F")


# ---------------------------------------------------------------------------
# Cell complex
# ---------------------------------------------------------------------------

def test_complex_has_expected_cell_counts() -> None:
    complex_ = build_go1_cell_complex()
    assert complex_.number_of_nodes == 12
    assert complex_.number_of_edges == 16
    assert complex_.number_of_faces == 5


def test_boundary_of_boundary_is_exactly_zero() -> None:
    """B1 @ B2 == 0 is what makes the Hodge Laplacians well-posed."""
    complex_ = build_go1_cell_complex()
    composition = complex_.boundary_1 @ complex_.boundary_2
    assert np.array_equal(composition, np.zeros_like(composition))


def test_every_edge_has_exactly_one_tail_and_one_head() -> None:
    complex_ = build_go1_cell_complex()
    for column in range(complex_.number_of_edges):
        entries = complex_.boundary_1[:, column]
        assert np.sum(entries == -1.0) == 1
        assert np.sum(entries == +1.0) == 1
        assert np.count_nonzero(entries) == 2


def test_exactly_four_virtual_closures_one_per_leg() -> None:
    complex_ = build_go1_cell_complex()
    assert sum(complex_.edge_is_virtual) == 4


def test_joint_index_and_name_round_trip() -> None:
    for index in range(NUMBER_OF_JOINTS):
        name = joint_name(index)
        leg, joint = name.split("_")
        assert joint_index(leg, joint) == index


def test_limb_faces_are_triangles_and_body_face_is_a_quadrilateral() -> None:
    complex_ = build_go1_cell_complex()
    for position, name in enumerate(complex_.face_names):
        cycle_length = len(complex_.faces[position])
        expected = 4 if name == "body_hip_ring" else 3
        assert cycle_length == expected, f"{name} bounded by {cycle_length} edges"


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def test_joint_features_have_expected_shape_batched_and_unbatched() -> None:
    assert build_joint_features(torch.zeros(OBSERVATION_DIMENSION)).shape == (
        NUMBER_OF_JOINTS,
        JOINT_FEATURE_DIMENSION,
    )
    assert build_joint_features(torch.zeros(5, OBSERVATION_DIMENSION)).shape == (
        5,
        NUMBER_OF_JOINTS,
        JOINT_FEATURE_DIMENSION,
    )


def test_per_joint_dynamic_columns_track_the_correct_actuator() -> None:
    """Joint i's feature row must carry joint i's q, q_dot, and previous action.

    A permutation here would be invisible in training curves but would scramble
    which actuator each output controls.
    """
    observation = torch.zeros(OBSERVATION_DIMENSION)
    for joint in range(NUMBER_OF_JOINTS):
        observation[12 + joint] = 100.0 + joint  # position block
        observation[24 + joint] = 200.0 + joint  # velocity block
        observation[36 + joint] = 300.0 + joint  # previous action block
    features = build_joint_features(observation)
    for joint in range(NUMBER_OF_JOINTS):
        assert features[joint, 12].item() == pytest.approx(100.0 + joint)
        assert features[joint, 13].item() == pytest.approx(200.0 + joint)
        assert features[joint, 14].item() == pytest.approx(300.0 + joint)


def test_shared_block_is_identical_across_joints() -> None:
    observation = torch.randn(OBSERVATION_DIMENSION)
    features = build_joint_features(observation)
    shared = features[:, :12]
    assert torch.allclose(shared, shared[0].expand_as(shared))


def test_static_descriptors_distinguish_every_joint() -> None:
    """No two joints may share an identity descriptor, or a shared-weight
    decoder could not tell them apart."""
    features = build_joint_features(torch.zeros(OBSERVATION_DIMENSION))
    descriptors = {tuple(features[joint, 15:].tolist()) for joint in range(NUMBER_OF_JOINTS)}
    assert len(descriptors) == NUMBER_OF_JOINTS


def test_rejects_wrong_observation_width() -> None:
    with pytest.raises(ValueError):
        build_joint_features(torch.zeros(OBSERVATION_DIMENSION + 1))


# ---------------------------------------------------------------------------
# Actors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ARCHITECTURES)
def test_actor_emits_one_distribution_per_joint(name: str) -> None:
    actor = build_actor(name, ActorConfiguration(hidden_dimension=48))
    mean, log_standard_deviation = actor(torch.randn(4, OBSERVATION_DIMENSION))
    assert mean.shape == (4, NUMBER_OF_JOINTS)
    assert log_standard_deviation.shape == (4, NUMBER_OF_JOINTS)


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_actions_are_bounded_by_the_tanh_squash(name: str) -> None:
    actor = build_actor(name, ActorConfiguration(hidden_dimension=48))
    actions = actor.act(torch.randn(16, OBSERVATION_DIMENSION))
    assert torch.all(actions.abs() <= 1.0)


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_gradients_reach_every_trainable_parameter(name: str) -> None:
    """A parameter with no gradient is dead capacity and silently breaks matching."""
    actor = build_actor(name, ActorConfiguration(hidden_dimension=32))
    mean, _ = actor(torch.randn(3, OBSERVATION_DIMENSION))
    mean.sum().backward()
    unused = [
        parameter_name
        for parameter_name, parameter in actor.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]
    assert not unused, f"{name} has parameters with no gradient: {unused}"


def test_face_actor_has_strictly_more_structure_than_edge_actor() -> None:
    """Hodge-F must add rank-2 machinery on top of Hodge-L, not replace it."""
    configuration = ActorConfiguration(hidden_dimension=64)
    edge_only = build_actor("Hodge-L", configuration)
    with_faces = build_actor("Hodge-F", ActorConfiguration(hidden_dimension=64))
    assert with_faces.trainable_parameter_count() > edge_only.trainable_parameter_count()
    assert edge_only.use_faces is False
    assert with_faces.use_faces is True


def test_capacity_matching_lands_within_five_percent() -> None:
    target = 260_000
    suite = build_matched_actor_suite(target)
    assert set(suite) == set(ARCHITECTURES)
    for name, (_, count) in suite.items():
        relative_error = abs(count - target) / target
        assert relative_error < 0.05, f"{name} missed target by {relative_error:.1%}"


def test_deterministic_action_is_reproducible() -> None:
    actor = build_actor("Hodge-F", ActorConfiguration(hidden_dimension=32))
    observation = torch.randn(2, OBSERVATION_DIMENSION)
    first = actor.act(observation, deterministic=True)
    second = actor.act(observation, deterministic=True)
    assert torch.allclose(first, second)


def test_mixing_coefficients_stay_in_the_open_unit_interval() -> None:
    """alpha is squashed by a sigmoid, so it can never reach 0 or 1."""
    actor = build_actor("Hodge-F", ActorConfiguration(hidden_dimension=32))
    for layer_report in actor.mixing_report():
        for value in layer_report.values():
            assert 0.0 < value < 1.0


# ---------------------------------------------------------------------------
# Degradation
# ---------------------------------------------------------------------------

def test_there_are_sixty_six_actuator_pairs() -> None:
    assert NUMBER_OF_PAIRS == 66
    assert len(set(ALL_ACTUATOR_PAIRS)) == 66


def test_split_is_a_disjoint_partition() -> None:
    split = build_degradation_split(held_out_count=22, seed=7)
    assert len(split.training_pairs) == 44
    assert len(split.held_out_pairs) == 22
    assert not set(split.training_pairs) & set(split.held_out_pairs)
    split.validate()


def test_split_is_reproducible_from_its_seed() -> None:
    assert build_degradation_split(seed=3) == build_degradation_split(seed=3)
    assert build_degradation_split(seed=3) != build_degradation_split(seed=4)


def test_torque_scaling_only_touches_the_degraded_pair() -> None:
    split = build_degradation_split(seed=0)
    generator = np.random.default_rng(0)
    sample = sample_training_degradation(split.training_pairs, generator)
    nominal = np.full(NUMBER_OF_JOINTS, 23.7, dtype=np.float32)
    degraded = apply_torque_scaling(nominal, sample)
    for joint in range(NUMBER_OF_JOINTS):
        if joint in sample.pair:
            continue
        assert degraded[joint] == pytest.approx(nominal[joint])


def test_torque_scaling_does_not_mutate_the_nominal_limits() -> None:
    """Cumulative in-place degradation would slowly disable the whole robot."""
    split = build_degradation_split(seed=0)
    generator = np.random.default_rng(1)
    sample = sample_training_degradation(split.training_pairs, generator)
    nominal = np.full(NUMBER_OF_JOINTS, 23.7, dtype=np.float32)
    original = nominal.copy()
    apply_torque_scaling(nominal, sample)
    assert np.array_equal(nominal, original)


def test_training_mixture_covers_all_three_labels() -> None:
    split = build_degradation_split(seed=0)
    generator = np.random.default_rng(12345)
    labels = {
        sample_training_degradation(split.training_pairs, generator).regime_label
        for _ in range(400)
    }
    assert labels == {"healthy", "weak", "dead"}


def test_evaluation_grid_is_deterministic_and_complete() -> None:
    split = build_degradation_split(seed=0)
    first = enumerate_evaluation_conditions(split.held_out_pairs)
    second = enumerate_evaluation_conditions(split.held_out_pairs)
    assert first == second
    assert len(first) == len(split.held_out_pairs) * 9


# ---------------------------------------------------------------------------
# Regimes and aggregation
# ---------------------------------------------------------------------------

def _outcome(architecture: str, seed: int, episode_return: float, fell: bool) -> RolloutOutcome:
    return RolloutOutcome(
        architecture=architecture,
        seed=seed,
        training_regime=Regime.DEGRADED,
        evaluation_regime=Regime.DEGRADED,
        episode_return=episode_return,
        fell=fell,
        commanded_velocity=(0.5, 0.0, 0.0),
        realised_velocity=(0.4, 0.0, 0.0),
    )


def test_standard_error_is_computed_across_seeds_not_episodes() -> None:
    """Many episodes from one seed must not shrink the error bar."""
    one_seed = [_outcome("Hodge-F", 11, 20.0 + index * 0.01, False) for index in range(200)]
    summary = summarise_regime_cell(
        one_seed,
        architecture="Hodge-F",
        training_regime=Regime.DEGRADED,
        evaluation_regime=Regime.DEGRADED,
    )
    assert summary.episode_count == 200
    assert summary.return_standard_error == 0.0  # a single seed carries no spread


def test_survival_rate_counts_falls() -> None:
    outcomes = [
        _outcome("Hodge-F", 11, 10.0, False),
        _outcome("Hodge-F", 12, 10.0, True),
    ]
    summary = summarise_regime_cell(
        outcomes,
        architecture="Hodge-F",
        training_regime=Regime.DEGRADED,
        evaluation_regime=Regime.DEGRADED,
    )
    assert summary.survival_rate == pytest.approx(0.5)


def test_paired_differences_drop_unmatched_seeds() -> None:
    outcomes = [
        _outcome("Hodge-F", 11, 22.0, False),
        _outcome("Hodge-F", 12, 24.0, False),
        _outcome("MLP-C", 11, 20.0, False),
        _outcome("MLP-C", 13, 30.0, False),  # seed 13 absent from Hodge-F
    ]
    differences = paired_seed_differences(
        outcomes,
        "Hodge-F",
        "MLP-C",
        training_regime=Regime.DEGRADED,
        evaluation_regime=Regime.DEGRADED,
    )
    assert set(differences) == {11}
    assert differences[11] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Training driver (exercised against a stub environment; no simulator required)
# ---------------------------------------------------------------------------

from holo.degradation.faults import DegradationSample  # noqa: E402
from holo.degradation.training import (  # noqa: E402
    DegradationTrainer,
    TrainingConfiguration,
    evaluate_held_out,
    generalised_advantage,
    tanh_normal_log_probability,
)


class _StubEnvironment:
    """Deterministic stand-in exposing the DegradableVectorEnvironment contract."""

    def __init__(self, number_of_environments: int = 4) -> None:
        self.number_of_environments = number_of_environments
        self.observation_dimension = OBSERVATION_DIMENSION
        self.privileged_observation_dimension = 123
        self.action_dimension = NUMBER_OF_JOINTS
        self.torque_scale = torch.ones(number_of_environments, NUMBER_OF_JOINTS)
        self.step_count = 0

    def reset(self):
        self.step_count = 0
        return (
            torch.zeros(self.number_of_environments, self.observation_dimension),
            torch.zeros(self.number_of_environments, self.privileged_observation_dimension),
        )

    def step(self, action):
        self.step_count += 1
        n = self.number_of_environments
        info = {
            "fell": torch.zeros(n, dtype=torch.bool),
            "commanded_velocity": torch.full((n, 3), 0.5),
            "realised_velocity": torch.full((n, 3), 0.4),
        }
        return (
            torch.zeros(n, self.observation_dimension),
            torch.zeros(n, self.privileged_observation_dimension),
            torch.full((n,), 0.1),
            torch.zeros(n),
            info,
        )

    def set_torque_scale(self, torque_scale):
        self.torque_scale = torque_scale


def test_tanh_log_probability_includes_the_squash_correction() -> None:
    """Omitting the Jacobian term silently biases the policy gradient."""
    mean = torch.zeros(2, 3)
    log_std = torch.zeros(2, 3)
    action = torch.full((2, 3), 0.9)
    corrected = tanh_normal_log_probability(mean, log_std, action)
    clamped = action.clamp(-1 + 1e-6, 1 - 1e-6)
    pre = torch.atanh(clamped)
    uncorrected = (
        -0.5 * pre.pow(2) - 0.5 * float(np.log(2 * np.pi))
    ).sum(dim=-1)
    assert not torch.allclose(corrected, uncorrected)


def test_advantage_masks_bootstrap_across_episode_boundaries() -> None:
    """A done flag must stop value leaking between different fault conditions."""
    rewards = torch.ones(3, 1)
    values = torch.zeros(3, 1)
    final = torch.zeros(1)
    with_done = torch.tensor([[0.0], [1.0], [0.0]])
    without = torch.zeros(3, 1)
    masked, _ = generalised_advantage(
        rewards, values, with_done, final, discount=0.99, gae_lambda=0.95
    )
    unmasked, _ = generalised_advantage(
        rewards, values, without, final, discount=0.99, gae_lambda=0.95
    )
    assert not torch.allclose(masked, unmasked)


def test_healthy_regime_applies_no_degradation() -> None:
    split = build_degradation_split(seed=0)
    trainer = DegradationTrainer(
        build_actor("Hodge-F", ActorConfiguration(hidden_dimension=32)),
        PrivilegedCritic(),
        _StubEnvironment(),
        split,
        regime=Regime.HEALTHY,
    )
    for condition in trainer.sample_episode_conditions():
        assert condition.torque_fractions == (1.0, 1.0)


def test_degraded_regime_draws_only_from_training_pairs() -> None:
    """A held-out pair leaking into training would invalidate the generalisation test."""
    split = build_degradation_split(seed=0)
    trainer = DegradationTrainer(
        build_actor("Hodge-F", ActorConfiguration(hidden_dimension=32)),
        PrivilegedCritic(),
        _StubEnvironment(number_of_environments=16),
        split,
        regime=Regime.DEGRADED,
    )
    held_out = set(split.held_out_pairs)
    for _ in range(20):
        for condition in trainer.sample_episode_conditions():
            assert condition.pair not in held_out


def test_training_step_runs_and_changes_parameters() -> None:
    split = build_degradation_split(seed=0)
    actor = build_actor("Hodge-F", ActorConfiguration(hidden_dimension=32))
    trainer = DegradationTrainer(
        actor,
        PrivilegedCritic(),
        _StubEnvironment(),
        split,
        regime=Regime.DEGRADED,
        configuration=TrainingConfiguration(steps_per_rollout=4, update_epochs=1, minibatch_count=2),
    )
    before = [p.detach().clone() for p in actor.parameters()]
    statistics = trainer.update(trainer.collect_rollout())
    assert set(statistics) == {"policy_loss", "value_loss", "entropy"}
    assert any(
        not torch.allclose(b, a) for b, a in zip(before, actor.parameters())
    ), "PPO update left every actor parameter unchanged"


def test_evaluation_uses_only_held_out_pairs() -> None:
    split = build_degradation_split(seed=0)
    actor = build_actor("Hodge-L", ActorConfiguration(hidden_dimension=32))
    outcomes = evaluate_held_out(
        actor,
        _StubEnvironment(number_of_environments=2),
        split,
        architecture="Hodge-L",
        seed=11,
        training_regime=Regime.DEGRADED,
        evaluation_regime=Regime.DEGRADED,
        episode_length=2,
    )
    training_pairs = set(split.training_pairs)
    assert outcomes
    for outcome in outcomes:
        assert outcome.actuator_pair not in training_pairs


# ---------------------------------------------------------------------------
# Dead capacity at every layer count, not just the default
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("layer_count", [2, 3, 4, 5])
@pytest.mark.parametrize("use_faces", [False, True])
def test_no_dead_parameters_at_any_supported_layer_count(
    layer_count: int, use_faces: bool
) -> None:
    """The live-rank schedule must leave nothing unreachable at any depth.

    The gradient test above only exercises the default four layers.  The
    schedule is derived from the layer count, so a shallower stack can strand
    parameters the default never strands, and in a capacity-matched comparison
    that dead capacity inflates one arm with weights that cannot learn.
    """
    from holo.degradation.actors import ActorConfiguration, MultiRankHodgeActor

    actor = MultiRankHodgeActor(
        ActorConfiguration(hidden_dimension=32, propagation_layers=layer_count),
        use_faces=use_faces,
    )
    mean, log_standard_deviation = actor(torch.randn(4, OBSERVATION_DIMENSION))
    (mean.sum() + log_standard_deviation.sum()).backward()
    dead = [
        name
        for name, parameter in actor.named_parameters()
        if parameter.requires_grad
        and (parameter.grad is None or torch.all(parameter.grad == 0))
    ]
    assert not dead, f"{len(dead)} parameter tensors receive no gradient: {dead}"


def test_a_single_layer_face_actor_is_refused_rather_than_built_dead() -> None:
    """One layer cannot carry face state to the readout, so it must not build."""
    from holo.degradation.actors import ActorConfiguration, MultiRankHodgeActor

    with pytest.raises(ValueError, match="at least two propagation layers"):
        MultiRankHodgeActor(
            ActorConfiguration(hidden_dimension=32, propagation_layers=1),
            use_faces=True,
        )
    # The node-edge actor is unaffected: edges reach rank 0 within one layer.
    MultiRankHodgeActor(
        ActorConfiguration(hidden_dimension=32, propagation_layers=1), use_faces=False
    )


# ---------------------------------------------------------------------------
# Held-out evaluation must not accumulate across episode boundaries
# ---------------------------------------------------------------------------

class _TerminatingStubEnvironment(_StubEnvironment):
    """Terminates environment 0 on step 2 and keeps running, as an autoreset does."""

    def __init__(self, number_of_environments: int = 2, terminate_at: int = 2) -> None:
        super().__init__(number_of_environments)
        self.terminate_at = int(terminate_at)

    def step(self, action):
        observation, privileged, reward, done, info = super().step(action)
        n = self.number_of_environments
        done = torch.zeros(n)
        fell = torch.zeros(n, dtype=torch.bool)
        if self.step_count == self.terminate_at:
            done[0] = 1.0
            fell[0] = True
        info = dict(info, fell=fell)
        return observation, privileged, reward, done, info


def test_evaluation_stops_crediting_an_environment_after_it_terminates() -> None:
    """A terminated environment must not bank reward from its replacement episode.

    The stub pays a constant 0.1 per step to every environment and terminates
    environment 0 at step 2.  Its episode return is therefore 0.2.  Summing the
    whole horizon instead would report 1.0, a five-fold inflation that grows the
    earlier a policy fails, so it does not average out.
    """
    split = build_degradation_split(seed=0)
    actor = build_actor("Hodge-L", ActorConfiguration(hidden_dimension=32))
    outcomes = evaluate_held_out(
        actor,
        _TerminatingStubEnvironment(number_of_environments=2, terminate_at=2),
        split,
        architecture="Hodge-L",
        seed=11,
        training_regime=Regime.DEGRADED,
        evaluation_regime=Regime.DEGRADED,
        episode_length=10,
    )
    first_condition = outcomes[:2]
    terminated, survivor = first_condition
    assert terminated.episode_return == pytest.approx(0.2)
    assert terminated.fell is True
    # The environment that never terminated still collects the full horizon.
    assert survivor.episode_return == pytest.approx(1.0)
    assert survivor.fell is False


# ---------------------------------------------------------------------------
# The Playground adapter must not accept a fault it cannot apply
# ---------------------------------------------------------------------------

def test_playground_adapter_refuses_a_degradation_it_cannot_deliver() -> None:
    """Ignoring the intervention would invalidate the four-cell design.

    ``set_torque_scale`` computes a per-environment force range that the jitted,
    model-closing step function can never read.  Accepting a degraded scale would
    run the D arms at full torque authority and report the result as compensation
    under actuator faults.
    """
    from holo.degradation.playground_env import PlaygroundDegradableEnvironment

    adapter = object.__new__(PlaygroundDegradableEnvironment)
    adapter.number_of_environments = 2
    adapter.action_dimension = NUMBER_OF_JOINTS
    adapter._nominal_force_range = np.tile(
        np.asarray([[-23.7, 23.7]]), (NUMBER_OF_JOINTS, 1)
    )

    healthy = np.ones((2, NUMBER_OF_JOINTS))
    adapter.set_torque_scale(healthy)  # the H regime is a genuine no-op

    degraded = healthy.copy()
    degraded[:, 3] = 0.0
    with pytest.raises(NotImplementedError, match="never reaches the simulator"):
        adapter.set_torque_scale(degraded)
