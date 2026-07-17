import numpy as np
import pytest
from pathlib import Path

from holo.deployment.controller import DeploymentControllerSpec
from holo.deployment.observation_contract import (
    observation_contract,
    require_summary_specific_force_contract,
    validate as validate_observation_contract,
)
from holo.sim.imu import SPECIFIC_FORCE_CONTRACT, normalized_specific_force


def test_constant_world_velocity_is_not_acceleration_when_body_rotates():
    angle = np.deg2rad(90.0)
    world_to_body = np.asarray(
        [[np.cos(angle), np.sin(angle), 0.0],
         [-np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]]
    )
    gravity_body = np.asarray([0.0, 0.0, -1.0])
    force = normalized_specific_force(
        np.asarray([1.0, 0.0, 0.0]),
        np.asarray([1.0, 0.0, 0.0]),
        world_to_body,
        gravity_body,
        0.02,
    )
    assert np.allclose(force, [0.0, 0.0, 1.0])


def test_world_acceleration_is_rotated_into_current_body_frame():
    world_to_body = np.asarray([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    force = normalized_specific_force(
        np.asarray([0.1962, 0.0, 0.0]),
        np.zeros(3),
        world_to_body,
        np.asarray([0.0, 0.0, -1.0]),
        0.02,
    )
    assert np.allclose(force, [0.0, -1.0, 1.0], atol=1e-6)


def test_specific_force_contract_is_versioned_and_rejects_bad_dt():
    assert SPECIFIC_FORCE_CONTRACT.startswith("normalized-specific-force-v2")
    with pytest.raises(ValueError, match="dt"):
        normalized_specific_force(np.zeros(3), np.zeros(3), np.eye(3), np.zeros(3), 0.0)


def _portable_summary() -> dict[str, object]:
    controller = DeploymentControllerSpec()
    policy = observation_contract(
        controller, history_steps=3, observation_clip=10.0,
        specific_force_contract=SPECIFIC_FORCE_CONTRACT,
    )
    return {
        "specific_force_contract": SPECIFIC_FORCE_CONTRACT,
        "observation_contract": {
            "specific_force_contract": SPECIFIC_FORCE_CONTRACT,
            "history_steps": 3,
        },
        "policy_observation_contract": policy,
    }


def test_portable_imu_identity_is_one_exact_contract_for_source_and_descendant():
    source = _portable_summary()
    descendant = _portable_summary()
    assert source["policy_observation_contract"] == descendant["policy_observation_contract"]
    require_summary_specific_force_contract(source)
    runtime = validate_observation_contract(
        source["policy_observation_contract"], DeploymentControllerSpec()
    )
    assert runtime.specific_force_contract == SPECIFIC_FORCE_CONTRACT


@pytest.mark.parametrize("location, value", [
    ("top", "specific-force-body-frame-v1"),
    ("nested", "anything-nonempty"),
    ("policy", "anything-nonempty"),
])
def test_portable_imu_identity_rejects_legacy_and_mismatched_strings(location, value):
    summary = _portable_summary()
    if location == "top":
        summary["specific_force_contract"] = value
    elif location == "nested":
        summary["observation_contract"]["specific_force_contract"] = value
    else:
        summary["policy_observation_contract"]["specific_force_contract"] = value
    with pytest.raises(ValueError, match="specific-force"):
        require_summary_specific_force_contract(summary)
