import numpy as np
import pytest


def _make_scales_deliberately_asymmetric(params, jnp):
    """Make the learned per-joint scales asymmetric; the policy must still symmetrize them."""
    from flax.core import freeze, unfreeze

    mutable = unfreeze(params)
    mutable["params"]["scale_logits"] = jnp.linspace(-1.7, 1.3, 12)
    return freeze(mutable)


@pytest.mark.parametrize(
    ("operation_name", "permutation", "flipped_rows", "shared_columns"),
    (
        ("left_right", (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8), (0, 3, 6, 9), (4, 5, 7, 9, 11, 13, 16)),
        ("fore_aft", (6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5), (1, 2, 4, 5, 7, 8, 10, 11), (3, 5, 6, 10, 11, 12, 15)),
        ("diagonal", (9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2), tuple(range(12)), (3, 4, 6, 7, 9, 10, 12, 13, 15, 16)),
    ),
)
def test_mjx_eq_hodge_policy_uses_signed_physical_group_action(
    operation_name,
    permutation,
    flipped_rows,
    shared_columns,
):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("brax")

    from scripts.train import make_structured_ppo_networks

    def identity_preprocess(observation, _parameters):
        return observation

    network = make_structured_ppo_networks(
        observation_size=12 * 21,
        action_size=12,
        preprocess_observations_fn=identity_preprocess,
        baseline="eq_hodge_shared",
        hidden_dimension=24,
        embedding_dimension=24,
        number_of_layers=1,
        value_hidden_layers=(32,),
        init_noise_std=0.2,
        frame_observation_dimension=21,
    )
    params = network.policy_network.init(jax.random.PRNGKey(7))
    params = _make_scales_deliberately_asymmetric(params, jnp)
    observations = jax.random.normal(jax.random.PRNGKey(8), (3, 12, 21))
    permutation = np.asarray(permutation)
    feature_signs = np.ones((12, 21), dtype=np.float32)
    feature_signs[:, shared_columns] = -1.0
    feature_signs[list(flipped_rows), :3] = -1.0
    transformed = observations[:, permutation, :] * jnp.asarray(feature_signs)

    original_logits = network.policy_network.apply(
        None, params, observations.reshape(3, -1)
    )
    transformed_logits = network.policy_network.apply(
        None, params, transformed.reshape(3, -1)
    )
    original_means = np.asarray(original_logits[:, :12])
    expected = original_means[:, permutation].copy()
    expected[:, flipped_rows] *= -1.0
    np.testing.assert_allclose(
        np.asarray(transformed_logits[:, :12]), expected, rtol=2e-5, atol=2e-5
    )
    expected_scales = np.asarray(original_logits[:, 12:])[:, permutation]
    np.testing.assert_allclose(
        np.asarray(transformed_logits[:, 12:]),
        expected_scales,
        rtol=2e-5,
        atol=2e-5,
    )


def test_mjx_eq_hodge_rejects_unsigned_legacy_frames():
    pytest.importorskip("jax")
    pytest.importorskip("brax")
    from scripts.train import make_structured_ppo_networks

    with pytest.raises(ValueError, match="21-column"):
        make_structured_ppo_networks(
            observation_size=12 * 14,
            action_size=12,
            preprocess_observations_fn=lambda observation, _: observation,
            baseline="eq_hodge_shared",
            hidden_dimension=16,
            embedding_dimension=16,
            number_of_layers=1,
            value_hidden_layers=(16,),
            init_noise_std=0.2,
            frame_observation_dimension=14,
        )


@pytest.mark.parametrize(
    "operation_name",
    ("identity", "wrong_cycle_1", "wrong_cycle_2", "wrong_cycle_3"),
)
def test_mjx_wrong_group_policy_uses_the_contract_bound_cyclic_action(
    operation_name,
):
    jax = pytest.importorskip("jax")
    pytest.importorskip("brax")

    from scripts.train import make_structured_ppo_networks
    from holo.course.contract import challenge_contract

    network = make_structured_ppo_networks(
        observation_size=12 * 21,
        action_size=12,
        preprocess_observations_fn=lambda observation, _parameters: observation,
        baseline="wrong_group_hodge_shared",
        hidden_dimension=24,
        embedding_dimension=24,
        number_of_layers=1,
        value_hidden_layers=(32,),
        init_noise_std=0.2,
        frame_observation_dimension=21,
    )
    params = network.policy_network.init(jax.random.PRNGKey(37))
    observations = jax.random.normal(jax.random.PRNGKey(38), (2, 12, 21))
    leg_permutation = dict(
        challenge_contract().symmetry_action.wrong_group_leg_target_to_source
    )[operation_name]
    joint_permutation = np.concatenate(
        [np.arange(source * 3, source * 3 + 3) for source in leg_permutation]
    )
    transformed = observations[:, joint_permutation, :]
    original_logits = network.policy_network.apply(
        None, params, observations.reshape(2, -1)
    )
    transformed_logits = network.policy_network.apply(
        None, params, transformed.reshape(2, -1)
    )
    np.testing.assert_allclose(
        np.asarray(transformed_logits[:, :12]),
        np.asarray(original_logits[:, :12])[:, joint_permutation],
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        np.asarray(transformed_logits[:, 12:]),
        np.asarray(original_logits[:, 12:])[:, joint_permutation],
        rtol=2e-5,
        atol=2e-5,
    )


@pytest.mark.parametrize(
    ("operation_name", "permutation", "flipped_rows", "shared_columns"),
    (
        ("identity", tuple(range(12)), (), ()),
        ("left_right", (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8), (0, 3, 6, 9), (4, 5, 7, 9, 11, 13, 16)),
        ("fore_aft", (6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5), (1, 2, 4, 5, 7, 8, 10, 11), (3, 5, 6, 10, 11, 12, 15)),
        ("diagonal", (9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2), tuple(range(12)), (3, 4, 6, 7, 9, 10, 12, 13, 15, 16)),
    ),
)
def test_mjx_sighted_policy_uses_the_physical_sensor_group_action(
    operation_name, permutation, flipped_rows, shared_columns
):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("brax")

    from scripts.train import make_structured_ppo_networks
    from holo.course.contract import challenge_contract
    from holo.course.sensing import symmetry_exteroception_permutation

    frame_width = 32
    network = make_structured_ppo_networks(
        observation_size=12 * frame_width,
        action_size=12,
        preprocess_observations_fn=lambda observation, _parameters: observation,
        baseline="eq_hodge_shared",
        hidden_dimension=24,
        embedding_dimension=24,
        number_of_layers=1,
        value_hidden_layers=(32,),
        init_noise_std=0.2,
        frame_observation_dimension=frame_width,
    )
    params = network.policy_network.init(jax.random.PRNGKey(27))
    params = _make_scales_deliberately_asymmetric(params, jnp)
    observations = jax.random.normal(jax.random.PRNGKey(28), (2, 12, frame_width))
    permutation = np.asarray(permutation)
    signs = np.ones((12, frame_width), dtype=np.float32)
    signs[:, shared_columns] = -1.0
    signs[list(flipped_rows), :3] = -1.0
    feature_permutation = np.arange(frame_width)
    feature_permutation[21:] = 21 + symmetry_exteroception_permutation(
        operation_name,
        height_grid_enabled=False,
        spec=challenge_contract(height_scan=False).exteroception,
    )
    transformed = (
        observations[:, permutation, :][:, :, feature_permutation] * jnp.asarray(signs)
    )
    original_logits = network.policy_network.apply(
        None, params, observations.reshape(2, -1)
    )
    transformed_logits = network.policy_network.apply(
        None, params, transformed.reshape(2, -1)
    )
    expected = np.asarray(original_logits[:, :12])[:, permutation].copy()
    expected[:, flipped_rows] *= -1.0
    np.testing.assert_allclose(
        np.asarray(transformed_logits[:, :12]), expected, rtol=2e-5, atol=2e-5
    )
    expected_scales = np.asarray(original_logits[:, 12:])[:, permutation]
    np.testing.assert_allclose(
        np.asarray(transformed_logits[:, 12:]),
        expected_scales,
        rtol=2e-5,
        atol=2e-5,
    )


@pytest.mark.parametrize(
    ("permutation", "flipped_rows", "shared_columns"),
    (
        ((3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8), (0, 3, 6, 9), (4, 5, 7, 9, 11, 13, 16)),
        ((6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5), (1, 2, 4, 5, 7, 8, 10, 11), (3, 5, 6, 10, 11, 12, 15)),
    ),
)
def test_mjx_eq_hodge_symmetrizes_an_asymmetric_running_normalizer(
    permutation, flipped_rows, shared_columns
):
    """Equivariance must hold for the full policy, including the affine input normalizer."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("brax")
    from flax import struct

    from scripts.train import make_structured_ppo_networks

    @struct.dataclass
    class RunningStatisticsLike:
        count: object
        mean: object
        summed_variance: object
        std: object

    def normalize(observation, parameters):
        return (observation - parameters.mean) / parameters.std

    network = make_structured_ppo_networks(
        observation_size=12 * 21,
        action_size=12,
        preprocess_observations_fn=normalize,
        baseline="eq_hodge_shared",
        hidden_dimension=24,
        embedding_dimension=24,
        number_of_layers=1,
        value_hidden_layers=(32,),
        init_noise_std=0.2,
        frame_observation_dimension=21,
    )
    params = network.policy_network.init(jax.random.PRNGKey(17))
    params = _make_scales_deliberately_asymmetric(params, jnp)
    size = 12 * 21
    normalizer = RunningStatisticsLike(
        count=jnp.asarray(100.0),
        mean=jnp.linspace(-0.9, 1.1, size),
        summed_variance=jnp.ones(size),
        std=jnp.linspace(0.3, 2.1, size),
    )
    observations = jax.random.normal(jax.random.PRNGKey(18), (2, 12, 21))
    feature_signs = np.ones((12, 21), dtype=np.float32)
    feature_signs[:, shared_columns] = -1.0
    feature_signs[list(flipped_rows), :3] = -1.0
    transformed = observations[:, np.asarray(permutation), :] * jnp.asarray(feature_signs)

    original_logits = network.policy_network.apply(
        normalizer, params, observations.reshape(2, -1)
    )
    transformed_logits = network.policy_network.apply(
        normalizer, params, transformed.reshape(2, -1)
    )
    expected = np.asarray(original_logits[:, :12])[:, np.asarray(permutation)].copy()
    expected[:, flipped_rows] *= -1.0
    np.testing.assert_allclose(
        np.asarray(transformed_logits[:, :12]), expected, rtol=2e-5, atol=2e-5
    )
    expected_scales = np.asarray(original_logits[:, 12:])[:, np.asarray(permutation)]
    np.testing.assert_allclose(
        np.asarray(transformed_logits[:, 12:]),
        expected_scales,
        rtol=2e-5,
        atol=2e-5,
    )
