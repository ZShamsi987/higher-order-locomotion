"""Executable portable policy-observation contract.

Every deployment backend consumes the serialized payload. It is more than a
shape check: the signed encoder normalization, feature and history ordering, and
clip bound must all match what the checkpoint was trained with.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping

import numpy as np

from holo.deployment.controller import DeploymentControllerSpec
from holo.sim.imu import SPECIFIC_FORCE_CONTRACT


FEATURE_ORDER = (
    "joint_position", "joint_velocity", "previous_action", "command_vx",
    "command_vy", "command_yaw", "linear_velocity_x_zero",
    "linear_velocity_y_zero", "linear_velocity_z_zero", "angular_velocity_x",
    "angular_velocity_y", "angular_velocity_z", "specific_force_x",
    "specific_force_y", "specific_force_z", "projected_gravity_x",
    "projected_gravity_y", "projected_gravity_z", "contact",
    "phase_sin_zero", "phase_cos_zero",
)
JOINT_ORDER = tuple(range(12))
FOOT_ORDER = ("FL", "FR", "RL", "RR")
ZERO_COLUMNS = (6, 7, 8, 19, 20)


@dataclass(frozen=True)
class RuntimeObservationContract:
    """Validated values used to construct one policy-facing raw frame."""

    controller: DeploymentControllerSpec
    history_steps: int
    observation_clip: float
    specific_force_contract: str
    contract_digest: str

    @property
    def frame_width(self) -> int:
        return len(FEATURE_ORDER)

    @property
    def observation_width(self) -> int:
        return len(JOINT_ORDER) * self.frame_width * self.history_steps

    def normalize_joint_state(
        self, joint_position: np.ndarray, joint_velocity: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply the exact signed MJX encoder normalization."""
        q = np.asarray(joint_position, dtype=np.float32)
        qd = np.asarray(joint_velocity, dtype=np.float32)
        if q.shape != (12,) or qd.shape != (12,):
            raise ValueError("joint state must contain 12 policy-ordered values")
        if not np.isfinite(q).all() or not np.isfinite(qd).all():
            raise ValueError("joint state must be finite")
        home = np.asarray(self.controller.home_pose, dtype=np.float32)
        half_range = np.asarray(self.controller.joint_half_ranges, dtype=np.float32)
        signs = np.asarray(self.controller.joint_signs, dtype=np.float32)
        return (q - home) * signs / half_range, qd * signs / 12.0


def observation_contract(
    controller: DeploymentControllerSpec,
    *,
    history_steps: int,
    observation_clip: float,
    specific_force_contract: str = SPECIFIC_FORCE_CONTRACT,
    foot_order=FOOT_ORDER,
) -> dict[str, object]:
    if history_steps < 1:
        raise ValueError("invalid history")
    if not np.isfinite(observation_clip) or observation_clip <= 0.0:
        raise ValueError("invalid observation clip")
    if specific_force_contract != SPECIFIC_FORCE_CONTRACT:
        raise ValueError("portable policy requires the current specific-force contract")
    return {
        "version": "policy-observation-v1",
        "joint_order": list(JOINT_ORDER),
        "foot_order": list(foot_order),
        "home_pose": list(controller.home_pose),
        "joint_half_ranges": list(controller.joint_half_ranges),
        "joint_signs": list(controller.joint_signs),
        "feature_order": list(FEATURE_ORDER),
        "history_order": "joint_major_oldest_to_newest",
        "privileged_zero_columns": list(ZERO_COLUMNS),
        "observation_clip": float(observation_clip),
        "specific_force_contract": specific_force_contract,
        "history_steps": history_steps,
        "controller_contract_sha256": controller.digest(),
    }


def digest(contract: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def parse(
    contract: Mapping[str, object], controller: DeploymentControllerSpec
) -> RuntimeObservationContract:
    """Reject any contract that cannot be consumed exactly at inference time."""
    expected = {
        "version", "joint_order", "foot_order", "home_pose", "joint_half_ranges",
        "joint_signs", "feature_order", "history_order", "privileged_zero_columns",
        "observation_clip", "specific_force_contract", "history_steps",
        "controller_contract_sha256",
    }
    if set(contract) != expected:
        raise ValueError("policy observation contract has missing or unknown fields")
    if (
        contract.get("version") != "policy-observation-v1"
        or tuple(contract["joint_order"]) != JOINT_ORDER
        or tuple(contract["foot_order"]) != FOOT_ORDER
        or tuple(contract["feature_order"]) != FEATURE_ORDER
        or tuple(contract["privileged_zero_columns"]) != ZERO_COLUMNS
        or contract.get("history_order") != "joint_major_oldest_to_newest"
        or contract.get("controller_contract_sha256") != controller.digest()
    ):
        raise ValueError("policy observation contract is incompatible")
    for field, expected_values in (
        ("home_pose", controller.home_pose),
        ("joint_half_ranges", controller.joint_half_ranges),
        ("joint_signs", controller.joint_signs),
    ):
        values = contract[field]
        if not isinstance(values, list) or len(values) != 12:
            raise ValueError(f"policy observation contract has invalid {field}")
        if not np.allclose(np.asarray(values, dtype=float), expected_values, rtol=0.0, atol=0.0):
            raise ValueError(f"policy observation contract {field} differs from controller")
    if any(float(value) == 0.0 for value in contract["joint_half_ranges"]):
        raise ValueError("policy observation contract has a zero joint range")
    history_steps = contract["history_steps"]
    clip = contract["observation_clip"]
    if isinstance(history_steps, bool) or not isinstance(history_steps, int) or history_steps < 1:
        raise ValueError("policy observation contract has invalid history")
    if isinstance(clip, bool) or not isinstance(clip, (int, float)) or not np.isfinite(clip) or clip <= 0:
        raise ValueError("policy observation contract has invalid clip")
    if contract["specific_force_contract"] != SPECIFIC_FORCE_CONTRACT:
        raise ValueError("policy observation contract has unsupported specific-force contract")
    return RuntimeObservationContract(
        controller=controller,
        history_steps=history_steps,
        observation_clip=float(clip),
        specific_force_contract=contract["specific_force_contract"],
        contract_digest=digest(contract),
    )


def validate(
    contract: Mapping[str, object], controller: DeploymentControllerSpec
) -> RuntimeObservationContract:
    """Compatibility alias returning the executable parsed contract."""
    return parse(contract, controller)


def require_summary_specific_force_contract(summary: Mapping[str, object]) -> None:
    """Require every serialized portable-policy identity to name the same IMU."""
    nested = summary.get("observation_contract")
    policy = summary.get("policy_observation_contract")
    if not isinstance(nested, Mapping) or not isinstance(policy, Mapping):
        raise ValueError("source summary lacks serialized observation contracts")
    identities = (
        summary.get("specific_force_contract"),
        nested.get("specific_force_contract"),
        policy.get("specific_force_contract"),
    )
    if any(identity != SPECIFIC_FORCE_CONTRACT for identity in identities):
        raise ValueError("source summary has mismatched or obsolete specific-force contracts")


def require_source_scenario_observation_contract(
    source: Mapping[str, object], readiness: Mapping[str, object]
) -> None:
    """Bind the readiness decision to the exact source IMU/observation payload."""
    require_summary_specific_force_contract(source)
    policy = source.get("policy_observation_contract")
    if not isinstance(policy, Mapping):
        raise ValueError("source summary lacks portable observation payload")
    source_digest = digest(policy)
    if source.get("policy_observation_contract_sha256") != source_digest:
        raise ValueError("source portable observation digest does not bind its payload")
    if readiness.get("policy_observation_contract_sha256") != source_digest:
        raise ValueError("source/scenario observation contract mismatch")
