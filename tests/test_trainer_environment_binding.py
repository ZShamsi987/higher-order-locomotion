from dataclasses import replace
from pathlib import Path

import pytest

from holo.deployment.controller import DeploymentControllerSpec
from holo.eval.gait_contract import (
    applied_environment,
    bind_policy_observation_identity,
    materialize_mjx_config,
    matched_policy_observation_contract,
    mjx_evaluation_environment,
    source_evaluation_contract,
    policy_network_contract,
    policy_observation_contract,
    validate_matched_policy_observation_contract,
)
from holo.sim.domain_randomization import DomainRandomizationConfig
from holo.sim.mjx_velocity_env import MJXVelocityConfig
from holo.tasks.reward_profiles import SIMPLE_REWARD_PROFILE
from holo.tasks.velocity import DEFAULT_REWARD_CONFIG, VelocityCommandRange
from scripts.train import contact_measurement_source


def _trainer_shaped_summary():
    config = MJXVelocityConfig(
        task="gait", robot="go2",
        command_range=VelocityCommandRange(0., .8, .25, .6, .1),
        reward_config=replace(DEFAULT_REWARD_CONFIG, reward_profile=SIMPLE_REWARD_PROFILE),
        use_gait_prior=False, use_phase_clock=False, phase_clock_observed=False,
        include_angular_velocity=True, include_contacts=True,
    )
    controller = DeploymentControllerSpec(policy_action_scale=1.)
    summary = {
        "task": "gait", "robot": "go2",
        "control_interface": "gait_coherence_feedback",
        "use_gait_prior": False, "use_phase_clock": False,
        "phase_clock_observed": False,
        "checkpoint_sha256": "a" * 64, "observation_contract": {"mode": "real"},
        "contact_measurement_source": {"version": "mjx_penetration_proxy_v1", "normal_stiffness_n_per_m": 10000.0, "semantics": "floor penetration proxy"},
        "mjx_evaluation_environment": mjx_evaluation_environment(
            config, DomainRandomizationConfig(), controller
        ),
    }
    summary.update({
        "baseline": "hodge_shared", "action_size": 12,
        "trainable_parameter_count": 1234,
        "training_config": {
            "policy_hidden_layers": [80, 80], "value_hidden_layers": [256, 256],
            "init_noise_std": 0.25,
        },
    })
    summary["observation_contract"].update({"frame_dimension": 21, "history_steps": 1})
    summary["policy_network_contract"] = policy_network_contract(summary)
    summary["policy_network_contract_sha256"] = __import__("hashlib").sha256(
        __import__("json").dumps(summary["policy_network_contract"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return summary


def test_trainer_summary_materializes_complete_environment_config() -> None:
    contract = source_evaluation_contract(_trainer_shaped_summary())
    config, randomization, controller = materialize_mjx_config(
        applied_environment(contract, robot="go2")
    )
    assert config.command_range == VelocityCommandRange(0., .8, .25, .6, .1)
    assert config.reward_config.reward_profile == SIMPLE_REWARD_PROFILE
    assert config.include_angular_velocity is True
    assert config.include_contacts is True
    assert randomization.enabled is False
    assert controller.policy_action_scale == 1.


def test_contact_measurement_source_is_explicit_and_stable() -> None:
    source = contact_measurement_source()
    assert source["version"] == "mjx_penetration_support_proxy_v2"
    assert source["normal_stiffness_n_per_m"] == 10000.0
    assert source["support_geometry_classes"] == [
        "terrain_or_floor",
        "designated_rigid_low_step_over_bar",
    ]
    assert "non-foot" in source["semantics"]


def test_trainer_uses_canonical_policy_network_digest() -> None:
    source = Path("scripts/train.py").read_text()
    assert (
        'summary["policy_network_contract_sha256"] = canonical_digest('
        in source
    )


def test_materializer_rejects_mutated_reward_or_missing_field() -> None:
    contract = source_evaluation_contract(_trainer_shaped_summary())
    applied = applied_environment(contract, robot="go2")
    applied["configuration"]["reward_spec_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="reward binding"):
        materialize_mjx_config(applied)

    applied = applied_environment(contract, robot="go2")
    applied["configuration"].pop("lateral_max")
    with pytest.raises(ValueError, match="incomplete"):
        materialize_mjx_config(applied)


def test_cpg_oscillator_is_internal_while_feedback_phase_slots_match() -> None:
    contract = source_evaluation_contract(_trainer_shaped_summary())
    source = applied_environment(contract, robot="go2")["configuration"]
    cpg = applied_environment(
        contract, robot="go2", cpg={"frequency_hz": 2.0, "amplitude_scale": 1.2}
    )["configuration"]
    assert source["use_gait_prior"] is False
    assert cpg["use_gait_prior"] is True
    assert cpg["use_phase_clock"] is True
    assert cpg["phase_clock_observed"] is False
    matched = matched_policy_observation_contract(source, cpg)
    validate_matched_policy_observation_contract(matched)
    assert matched["source_policy_observation_contract"]["phase_channel_values"] == [0.0, 0.0]
    assert matched["cpg_policy_observation_contract"]["phase_channel_values"] == [0.0, 0.0]
    cpg_config, _randomization, _controller = materialize_mjx_config(
        {**applied_environment(contract, robot="go2", cpg={"frequency_hz": 2.0, "amplitude_scale": 1.2})}
    )
    assert cpg_config.gait_prior_frequency_hz == 2.0
    assert cpg_config.gait_prior_amplitude_scale == 1.2


def test_serialized_environment_rejoins_checkpoint_identity_for_observations() -> None:
    contract = source_evaluation_contract(_trainer_shaped_summary())
    serialized = contract["environment"]
    assert "task" not in serialized
    assert "robot" not in serialized
    bound = bind_policy_observation_identity(
        serialized, task="gait", robot="go2"
    )
    observation = policy_observation_contract(bound)
    assert observation["per_joint_feature_count"] == 21
    assert observation["policy_observation_dimensions"] == 252
    with pytest.raises(ValueError, match="conflicts on task"):
        bind_policy_observation_identity(bound, task="velocity", robot="go2")


def test_observation_contract_rejects_phase_exposure_or_digest_tampering() -> None:
    contract = source_evaluation_contract(_trainer_shaped_summary())
    source = applied_environment(contract, robot="go2")["configuration"]
    cpg = applied_environment(
        contract, robot="go2", cpg={"frequency_hz": 1.0, "amplitude_scale": 1.0}
    )["configuration"]
    matched = matched_policy_observation_contract(source, cpg)
    matched["cpg_policy_observation_contract"]["phase_channel_values"] = ["sin(gait_phase)", "cos(gait_phase)"]
    with pytest.raises(ValueError, match="digest mismatch"):
        validate_matched_policy_observation_contract(matched)
