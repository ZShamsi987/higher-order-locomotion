"""Content-addressed simulation-to-real parity contract that cannot arm hardware.

Collects the actuator, observation, randomization, controller, and contact
estimator bindings from a training summary.  The contract is informational:
building or validating it never authorizes hardware, which still requires
scenario calibration and the C1 to C5 courses.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping


SIM2REAL_CONTRACT_VERSION = "sim-to-real-parity-v1-non-arming"


def _digest(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


@dataclass(frozen=True)
class SimToRealParityContract:
    version: str
    actuator: Mapping[str, object]
    observation: Mapping[str, object]
    randomization: Mapping[str, object]
    controller: Mapping[str, object]
    contact_estimator: Mapping[str, object]
    hardware_authorization: bool = False
    authorization_reason: str = "NON_ARMING_CONTRACT_SCENARIO_AND_C1_C5_REMAIN_REQUIRED"

    def __post_init__(self) -> None:
        if self.version != SIM2REAL_CONTRACT_VERSION:
            raise ValueError("unsupported sim-to-real parity contract")
        if self.hardware_authorization is not False:
            raise ValueError("a parity contract cannot authorize hardware")
        for name in (
            "actuator", "observation", "randomization", "controller",
            "contact_estimator",
        ):
            if not isinstance(getattr(self, name), Mapping) or not getattr(self, name):
                raise ValueError(f"sim-to-real contract lacks {name} binding")

    def digest(self) -> str:
        return _digest(asdict(self))

    def hardware_decision(self) -> dict[str, object]:
        return {
            "decision": "NO_GO",
            "authorized": False,
            "reason": self.authorization_reason,
            "required_before_hardware": ["scenario calibration", "C1", "C2", "C3", "C4", "C5"],
        }


def sim_to_real_contract_from_summary(
    summary: Mapping[str, object],
) -> SimToRealParityContract:
    """Consolidate exact trainer bindings; do not infer omitted defaults."""

    required = (
        "model_sha256", "hardware_torque_limits_nm", "observation_contract",
        "domain_randomization", "deployment_controller", "deployment_controller_hash",
        "contact_estimator", "contact_estimator_hash", "policy_action_scale",
        "actuator_gain_scale", "motor_strength_scale",
    )
    missing = [name for name in required if name not in summary]
    if missing:
        raise ValueError(f"training summary lacks sim-to-real fields: {missing}")
    for name in (
        "observation_contract", "domain_randomization", "deployment_controller",
        "contact_estimator",
    ):
        if not isinstance(summary[name], Mapping):
            raise ValueError(f"training summary {name} is not serialized")
    return SimToRealParityContract(
        version=SIM2REAL_CONTRACT_VERSION,
        actuator={
            "model_sha256": summary["model_sha256"],
            "hardware_torque_limits_nm": summary["hardware_torque_limits_nm"],
            "policy_action_scale": summary["policy_action_scale"],
            "actuator_gain_scale": summary["actuator_gain_scale"],
            "motor_strength_scale": summary["motor_strength_scale"],
        },
        observation=dict(summary["observation_contract"]),
        randomization=dict(summary["domain_randomization"]),
        controller={
            "payload": dict(summary["deployment_controller"]),
            "sha256": summary["deployment_controller_hash"],
        },
        contact_estimator={
            "payload": dict(summary["contact_estimator"]),
            "sha256": summary["contact_estimator_hash"],
        },
    )


def validate_sim_to_real_artifact(artifact: Mapping[str, object]) -> SimToRealParityContract:
    contract = SimToRealParityContract(**artifact)
    if artifact.get("hardware_authorization") is not False:
        raise ValueError("sim-to-real artifact attempted to arm hardware")
    return contract


__all__ = [
    "SIM2REAL_CONTRACT_VERSION", "SimToRealParityContract",
    "sim_to_real_contract_from_summary", "validate_sim_to_real_artifact",
]
