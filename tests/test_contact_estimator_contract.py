from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from holo.deployment.contact_estimator import (
    ContactEstimatorSpec,
    initialize_contact_estimate_from_force,
    initialize_contact_estimate_from_force_jax,
    initial_contact_state,
    update_contact_estimate,
)


def test_measured_reset_matches_mjx_physx_and_hardware_first_contact_frame():
    spec = ContactEstimatorSpec(
        force_on_threshold_n=5.0, force_off_threshold_n=3.0,
        low_pass_alpha=0.5, latency_steps=1,
    )
    raw = np.asarray([8.0, 4.0, 7.0, 0.0], dtype=np.float32)
    observed, filtered, current, history = initialize_contact_estimate_from_force(raw, spec)
    np.testing.assert_allclose(filtered, raw)
    np.testing.assert_allclose(current, [1.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(observed, current)
    np.testing.assert_allclose(history, np.repeat(current[None, :], 2, axis=0))
    jax = pytest.importorskip("jax")
    jax_values = initialize_contact_estimate_from_force_jax(jax.numpy.asarray(raw), spec)
    for actual, expected in zip(jax_values, (observed, filtered, current, history)):
        np.testing.assert_allclose(np.asarray(actual), expected)


def test_hardware_contact_reset_rejects_missing_or_nonfinite_force_before_policy_inference():
    spec = ContactEstimatorSpec()
    with pytest.raises(ValueError, match="finite four-foot"):
        initialize_contact_estimate_from_force(np.asarray([1.0, 2.0, np.nan, 4.0]), spec)
    with pytest.raises(ValueError, match="finite four-foot"):
        initialize_contact_estimate_from_force(np.asarray([1.0, 2.0, 3.0]), spec)


def test_force_contact_hysteresis_filter_and_latency_are_causal():
    spec = ContactEstimatorSpec(
        force_on_threshold_n=5.0,
        force_off_threshold_n=3.0,
        low_pass_alpha=1.0,
        latency_steps=1,
    )
    filtered, current, history = initial_contact_state((), spec)
    delayed, filtered, current, history = update_contact_estimate(
        np.asarray([6.0, 0.0, 0.0, 0.0]), filtered, current, history, spec
    )
    assert delayed.tolist() == [0.0, 0.0, 0.0, 0.0]
    delayed, filtered, current, history = update_contact_estimate(
        np.asarray([4.0, 0.0, 0.0, 0.0]), filtered, current, history, spec
    )
    assert delayed.tolist() == [1.0, 0.0, 0.0, 0.0]
    assert history[-1, 0] == 1.0  # hysteresis retains contact below the on threshold
    delayed, filtered, current, history = update_contact_estimate(
        np.asarray([2.0, 0.0, 0.0, 0.0]), filtered, current, history, spec
    )
    assert history[-1, 0] == 0.0


def test_dropout_is_part_of_the_hashed_contract():
    base = ContactEstimatorSpec()
    stressed = replace(base, dropout_probability=0.1)
    assert base.digest() != stressed.digest()


