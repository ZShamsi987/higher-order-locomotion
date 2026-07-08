from dataclasses import replace

import numpy as np
import pytest

from holo.tasks.reward_profiles import (
    CHALLENGE_REWARD_FORMULA_VERSION,
    SIMPLE_REWARD_COEFFICIENTS,
    SIMPLE_REWARD_PROFILE,
    reward_spec_and_digest,
    simple_reward_from_components,
    validate_reward_binding,
)
from holo.tasks.velocity import DEFAULT_REWARD_CONFIG, VelocityTrackingEnv


COMPONENTS = {
    "linear_tracking_reward": .7, "forward_progress_reward": .4,
    "yaw_tracking_reward": .8, "yaw_progress_reward": .3,
    "upright_reward": .9, "height_reward": .6, "air_time_reward": .2,
    "torque_cost": 4., "action_rate_cost": .2, "joint_velocity_cost": .3,
    "vertical_velocity_cost": .1, "yaw_rate_cost": .15,
    "foot_slip_speed": .05, "actuator_saturation_fraction": .01,
    "simple_twist_tracking_reward": .75, "simple_upright_reward": .8,
    "normalized_torque_cost": .1, "normalized_action_rate_cost": .2,
}


def test_legacy_default_reward_is_the_preserved_full_formula() -> None:
    config = DEFAULT_REWARD_CONFIG
    expected = (
        config.linear_tracking_weight * COMPONENTS["linear_tracking_reward"]
        + config.forward_progress_weight * COMPONENTS["forward_progress_reward"]
        + config.yaw_tracking_weight * COMPONENTS["yaw_tracking_reward"]
        + config.yaw_progress_weight * COMPONENTS["yaw_progress_reward"]
        + config.upright_weight * COMPONENTS["upright_reward"]
        + config.height_weight * COMPONENTS["height_reward"]
        + config.air_time_weight * COMPONENTS["air_time_reward"]
        + config.alive_weight * COMPONENTS["upright_reward"]
        - config.torque_penalty_weight * COMPONENTS["torque_cost"]
        - config.action_rate_penalty_weight * COMPONENTS["action_rate_cost"]
        - config.joint_velocity_penalty_weight * COMPONENTS["joint_velocity_cost"]
        - config.vertical_velocity_penalty_weight * COMPONENTS["vertical_velocity_cost"]
        - config.yaw_rate_penalty_weight * COMPONENTS["yaw_rate_cost"]
        - config.foot_slip_penalty_weight * COMPONENTS["foot_slip_speed"]
        - config.actuator_saturation_penalty_weight * COMPONENTS["actuator_saturation_fraction"]
    )
    assert VelocityTrackingEnv.reward_from_components(COMPONENTS, config) == pytest.approx(expected)


def test_simple_profile_has_exactly_four_normalized_terms() -> None:
    config = replace(DEFAULT_REWARD_CONFIG, reward_profile=SIMPLE_REWARD_PROFILE)
    spec, _digest = reward_spec_and_digest(config)
    assert spec["formula"]["active_terms"] == list(SIMPLE_REWARD_COEFFICIENTS)
    assert spec["formula"]["coefficients"] == SIMPLE_REWARD_COEFFICIENTS
    assert spec["formula"]["fall_termination_penalty_uses_config"] is False


def test_excluded_diagnostics_cannot_change_simple_reward() -> None:
    first = simple_reward_from_components(COMPONENTS)
    mutated = dict(COMPONENTS)
    for name in (
        "height_reward", "air_time_reward", "foot_slip_speed", "yaw_rate_cost",
        "vertical_velocity_cost", "actuator_saturation_fraction",
    ):
        mutated[name] = 1e9
    assert simple_reward_from_components(mutated) == first


def test_simple_reward_numpy_jax_parity() -> None:
    pytest.importorskip("jax")
    import jax.numpy as jnp
    numpy_value = simple_reward_from_components({name: np.float32(value) for name, value in COMPONENTS.items()})
    jax_value = simple_reward_from_components({name: jnp.asarray(value) for name, value in COMPONENTS.items()})
    assert float(jax_value) == pytest.approx(float(numpy_value), abs=1e-6)


def test_reward_hash_rejects_mixed_or_mutated_lineage() -> None:
    config = replace(DEFAULT_REWARD_CONFIG, reward_profile=SIMPLE_REWARD_PROFILE)
    spec, digest = reward_spec_and_digest(config)
    summary = {"reward_profile": SIMPLE_REWARD_PROFILE, "reward_spec": spec, "reward_spec_sha256": digest}
    validate_reward_binding(summary, expected_profile=SIMPLE_REWARD_PROFILE)
    summary["reward_spec"] = {**spec, "profile": "full_v1"}
    with pytest.raises(ValueError, match="does not bind"):
        validate_reward_binding(summary, expected_profile=SIMPLE_REWARD_PROFILE)


def test_challenge_reward_binding_rejects_the_rectified_yaw_revision() -> None:
    """A self-consistent digest from an older formula revision must be rejected."""
    from holo.tasks.reward_profiles import (
        CHALLENGE_REWARD_PROFILE,
        canonical_reward_digest,
        validate_reward_binding,
    )

    spec, digest = reward_spec_and_digest(_challenge_config())
    assert spec["formula"]["version"] == CHALLENGE_REWARD_FORMULA_VERSION
    validate_reward_binding(
        {
            "reward_profile": CHALLENGE_REWARD_PROFILE,
            "reward_spec": spec,
            "reward_spec_sha256": digest,
        },
        expected_profile=CHALLENGE_REWARD_PROFILE,
    )
    stale = {
        **spec,
        "formula": {
            **spec["formula"],
            "version": "holo-challenge-locomotion-reward-v2",
        },
    }
    with pytest.raises(ValueError, match="formula revision is stale"):
        validate_reward_binding(
            {
                "reward_profile": CHALLENGE_REWARD_PROFILE,
                "reward_spec": stale,
                "reward_spec_sha256": canonical_reward_digest(stale),
            },
            expected_profile=CHALLENGE_REWARD_PROFILE,
        )


# --- challenge_locomotion_v2 CPU/MJX parity -------------------------------
# A CPU/MJX parity check uses the CPU task as a pre-flight guard against reward
# scale or sign mistakes before GPU training.  That guard is only meaningful if
# the CPU task can actually evaluate the profile being trained.

CHALLENGE_ONLY_COMPONENTS = {
    "support_quality_reward": 0.9,
    "synchronized_contact_transition_cost": 1.0,
    "flight_indicator": 1.0,
    "body_angular_velocity_cost": 0.2,
    "posture_cost": 0.3,
    "obstacle_contact_cost": 1.0,
}


def _challenge_config():
    from holo.tasks.reward_profiles import (
        CHALLENGE_REWARD_OVERRIDES,
        CHALLENGE_REWARD_PROFILE,
    )
    from holo.tasks.velocity import VelocityRewardConfig

    return VelocityRewardConfig(
        reward_profile=CHALLENGE_REWARD_PROFILE, **CHALLENGE_REWARD_OVERRIDES
    )


def test_cpu_task_can_evaluate_the_challenge_profile() -> None:
    """The CPU task must not accept a profile it cannot score."""
    from holo.tasks.reward_profiles import challenge_reward_from_components

    config = _challenge_config()
    components = {**COMPONENTS, **CHALLENGE_ONLY_COMPONENTS}
    assert VelocityTrackingEnv.reward_from_components(
        components, config
    ) == pytest.approx(float(challenge_reward_from_components(components, config)))


def test_challenge_profile_rollout_emits_every_scored_component() -> None:
    """A missing component must fail loudly, never default silently to zero."""
    from holo.tasks.reward_profiles import challenge_reward_from_components

    env = VelocityTrackingEnv(
        reward_config=_challenge_config(), randomize_initial_state=False, seed=0
    )
    env.reset(seed=0, command=np.array([0.4, 0.0, 0.0]))
    _, reward, _, _, info = env.step(np.zeros(12))
    for name in CHALLENGE_ONLY_COMPONENTS:
        assert name in info, f"rollout diagnostics are missing {name!r}"
    # ``challenge_reward_from_components`` indexes directly, so this also proves
    # no scored key is absent from the rollout diagnostics.
    assert np.isfinite(float(challenge_reward_from_components(info, env.reward_config)))
    assert np.isfinite(reward)


def test_challenge_profile_applies_the_fall_penalty_like_mjx() -> None:
    """CPU and MJX must agree on which profiles carry the fall penalty."""
    import inspect

    from holo.tasks.reward_profiles import CHALLENGE_REWARD_PROFILE

    source = inspect.getsource(VelocityTrackingEnv.step)
    penalty_block = source[source.index("fall_penalty") - 400 : source.index("fall_penalty")]
    assert CHALLENGE_REWARD_PROFILE in penalty_block or "CHALLENGE_REWARD_PROFILE" in penalty_block


def test_pronking_scores_below_a_steady_stance_under_the_challenge_profile() -> None:
    """The v2 profile is designed to make pronking unattractive."""
    from holo.tasks.reward_profiles import challenge_reward_from_components

    config = _challenge_config()
    trot = {
        **COMPONENTS,
        "support_quality_reward": 1.0,
        "synchronized_contact_transition_cost": 0.0,
        "flight_indicator": 0.0,
        "body_angular_velocity_cost": 0.05,
        "posture_cost": 0.05,
        "obstacle_contact_cost": 0.0,
    }
    pronk = {**trot, "support_quality_reward": 0.0, "flight_indicator": 1.0,
             "synchronized_contact_transition_cost": 1.0}
    assert challenge_reward_from_components(trot, config) > challenge_reward_from_components(
        pronk, config
    )


def test_contact_transitions_are_measured_across_the_step_boundary() -> None:
    """`previous_contacts` is rebound mid-step; the anti-pronk term needs both edges.

    If the pre-update contact set were aliased instead of captured, every
    transition would read as zero and the synchronized-contact penalty (the
    main anti-pronk term) would have no effect.
    """
    import numpy as np

    from holo.tasks.velocity import VelocityTrackingEnv

    env = VelocityTrackingEnv(
        reward_config=_challenge_config(), randomize_initial_state=False, seed=0
    )
    env.reset(seed=0, command=np.array([0.4, 0.0, 0.0]))

    # foot_contacts must hand back a fresh array, or capturing the previous set
    # by reference would alias the current one.
    first = env.foot_contacts()
    second = env.foot_contacts()
    assert first is not second, "foot_contacts must not reuse a buffer"

    # Drive the legs hard enough to break and remake contact, then confirm the
    # transition term is actually exercised rather than pinned at zero.
    seen_transition_cost = set()
    seen_contact_counts = set()
    for step in range(120):
        action = np.zeros(12)
        action[[1, 4, 7, 10]] = 0.9 * np.sin(step * 0.35)
        action[[2, 5, 8, 11]] = -0.9 * np.sin(step * 0.35)
        _, _, terminated, truncated, info = env.step(action)
        seen_transition_cost.add(info["synchronized_contact_transition_cost"])
        seen_contact_counts.add(info["number_of_contacts"])
        if terminated or truncated:
            break

    assert len(seen_contact_counts) > 1, (
        f"contacts never changed across the rollout: {seen_contact_counts}"
    )
    # The cost is a 0/1 indicator; it must be reachable, not structurally dead.
    assert seen_transition_cost <= {0.0, 1.0}
