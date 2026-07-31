"""JAX compile smoke test for both RHMP metric parameterizations (needs jax, flax, brax)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("flax")
pytest.importorskip("brax")

from scripts.train import make_structured_ppo_networks


@pytest.mark.parametrize("baseline", ("rhmp_diag_shared", "rhmp_rank8_shared"))
def test_rhmp_jax_policy_initializes_and_applies_finitely(baseline: str) -> None:
    def identity(observations, _parameters):
        return observations

    networks = make_structured_ppo_networks(
        observation_size=12 * 21,
        action_size=12,
        preprocess_observations_fn=identity,
        baseline=baseline,
        hidden_dimension=32,
        embedding_dimension=32,
        number_of_layers=2,
        value_hidden_layers=(32, 32),
        init_noise_std=0.25,
        frame_observation_dimension=21,
    )
    parameters = networks.policy_network.init(jax.random.PRNGKey(9))
    logits = networks.policy_network.apply(
        None, parameters, jnp.zeros((2, 12 * 21), dtype=jnp.float32)
    )
    assert logits.shape == (2, 24)
    assert np.isfinite(np.asarray(logits)).all()
