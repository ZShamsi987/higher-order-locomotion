"""Source-bound environments for the deployment-scenario evaluation.

Each scenario (latency, sensor noise, mass, friction, or motor stress) starts from
the environment recorded in the checkpoint's training summary.  Only the declared
scenario fields may change before the MJX environment is created.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Mapping

from holo.eval.gait_contract import (
    APPLIED_ENVIRONMENT_VERSION,
    bound_mjx_environment,
    canonical_digest,
    materialize_mjx_config,
)


SCENARIO_NOMINAL_PERTURBATIONS: dict[str, object] = {
    "action_latency_steps": 0,
    "action_latency_min_steps": None,
    "action_latency_max_steps": None,
    "observation_noise_std": 0.0,
    "observation_noise_std_min": None,
    "observation_noise_std_max": None,
    "contact_dropout_probability": 0.0,
}

# No scenario may inherit an episode-sampled training range. These are evaluation
# treatments, so every observation/action perturbation is fixed before the
# environment is constructed.
SCENARIO_PATCHES: dict[str, dict[str, object]] = {
    "nominal": dict(SCENARIO_NOMINAL_PERTURBATIONS),
    # The separately trained privileged checkpoint/summary is selected by the
    # launcher.  This patch may only expose its already-trained observation mask.
    "privileged_observation": {
        **SCENARIO_NOMINAL_PERTURBATIONS, "observation_mode": "full",
    },
    "real_observation": dict(SCENARIO_NOMINAL_PERTURBATIONS),
    "mass_low": {**SCENARIO_NOMINAL_PERTURBATIONS, "mass_scale": 0.80},
    "mass_high": {**SCENARIO_NOMINAL_PERTURBATIONS, "mass_scale": 1.20},
    "friction_low": {**SCENARIO_NOMINAL_PERTURBATIONS, "friction_scale": 0.55},
    "friction_high": {**SCENARIO_NOMINAL_PERTURBATIONS, "friction_scale": 1.35},
    "motor_low": {**SCENARIO_NOMINAL_PERTURBATIONS, "motor_strength_scale": 0.80},
    "latency": {
        **SCENARIO_NOMINAL_PERTURBATIONS, "action_latency_steps": 2,
    },
    "sensor_noise": {
        **SCENARIO_NOMINAL_PERTURBATIONS, "observation_noise_std": 0.025,
        "contact_dropout_probability": 0.10,
    },
}

SCENARIO_CONTRACT_VERSION = "scenario-scenario-contract-v2-deterministic-c3"
SCENARIO_STOCHASTIC_FIELDS = (
    "action_latency_steps", "action_latency_min_steps", "action_latency_max_steps",
    "observation_noise_std", "observation_noise_std_min", "observation_noise_std_max",
    "contact_dropout_probability",
)
SCENARIO_REALIZED_TRACE_FIELDS = SCENARIO_STOCHASTIC_FIELDS + (
    "contact_estimator_force_noise_std_n",
)

SCENARIO_PATCHABLE_FIELDS = frozenset({
    "observation_mode", "mass_scale", "friction_scale", "motor_strength_scale",
    "action_latency_steps", "action_latency_min_steps", "action_latency_max_steps",
    "observation_noise_std", "observation_noise_std_min", "observation_noise_std_max",
    "contact_dropout_probability",
})


def scenario_contract(scenario: str, environment: Mapping[str, object]) -> dict[str, object]:
    """Return the hashable, fully resolved treatment for one scenario."""
    if scenario not in SCENARIO_PATCHES:
        raise ValueError(f"unknown scenario {scenario!r}")
    missing = [field for field in SCENARIO_STOCHASTIC_FIELDS if field not in environment]
    if missing:
        raise ValueError(f"scenario environment lacks perturbation fields: {missing}")
    contract = {
        "version": SCENARIO_CONTRACT_VERSION,
        "scenario": scenario,
        **{field: environment[field] for field in SCENARIO_STOCHASTIC_FIELDS},
    }
    contact_estimator = environment.get("contact_estimator")
    if not isinstance(contact_estimator, Mapping):
        raise ValueError("scenario environment lacks its serialized contact estimator")
    contract["contact_estimator_force_noise_std_n"] = contact_estimator.get(
        "force_noise_std_n"
    )
    if contract["action_latency_min_steps"] is not None or contract["action_latency_max_steps"] is not None:
        raise ValueError("scenario fixed scenario leaves an action-latency range active")
    if contract["observation_noise_std_min"] is not None or contract["observation_noise_std_max"] is not None:
        raise ValueError("scenario fixed scenario leaves an observation-noise range active")
    return contract


@dataclass(frozen=True)
class ScenarioEnvironmentBinding:
    """The source environment, declared scenario patch, and exact result."""

    scenario: str
    task: str
    robot: str
    source_environment: dict[str, object]
    patch: dict[str, object]
    resulting_environment: dict[str, object]

    def provenance(self) -> dict[str, object]:
        environment = self.resulting_environment
        return {
            "scenario_source_environment": self.source_environment,
            "scenario_source_environment_sha256": canonical_digest(self.source_environment),
            "scenario_patch": self.patch,
            "scenario_resulting_environment_sha256": canonical_digest(environment),
            "scenario_controller_sha256": environment["deployment_controller_hash"],
            "scenario_contact_estimator_sha256": environment["contact_estimator_hash"],
            "scenario_reward_spec_sha256": environment["reward_spec_sha256"],
            "evaluation_scenario_contract": scenario_contract(
                self.scenario, environment
            ),
            "evaluation_scenario_contract_sha256": canonical_digest(
                scenario_contract(self.scenario, environment)
            ),
            **{
                field: environment[field]
                for field in SCENARIO_STOCHASTIC_FIELDS
            },
        }


def _apply_patch(
    source_environment: Mapping[str, object], patch: Mapping[str, object]
) -> dict[str, object]:
    unknown = set(patch).difference(SCENARIO_PATCHABLE_FIELDS)
    if unknown:
        raise ValueError(f"scenario patch has undeclared fields: {sorted(unknown)}")
    result = deepcopy(dict(source_environment))
    for field, value in patch.items():
        if field not in result:
            raise ValueError(f"scenario patch targets missing field {field}")
        result[field] = value
    changed = {
        field for field in result
        if result[field] != source_environment[field]
    }
    if not changed.issubset(SCENARIO_PATCHABLE_FIELDS):
        raise ValueError("scenario patch changed a source-bound field")
    return result


def bind_scenario_environment(
    source_summary: Mapping[str, object], scenario: str
) -> ScenarioEnvironmentBinding:
    """Validate a source summary and apply one finite, declared scenario treatment."""
    if scenario not in SCENARIO_PATCHES:
        raise ValueError(f"unknown scenario {scenario!r}")
    task, robot = source_summary.get("task"), source_summary.get("robot")
    if task not in {"velocity", "gait", "primitive"} or not isinstance(robot, str):
        raise ValueError("scenario source summary lacks task/robot identity")
    source = bound_mjx_environment(source_summary)
    patch = deepcopy(SCENARIO_PATCHES[scenario])
    if scenario == "privileged_observation" and source["observation_mode"] != "full":
        raise ValueError(
            "scenario privileged_observation requires its separately trained privileged summary"
        )
    if scenario != "privileged_observation" and source["observation_mode"] != "real":
        raise ValueError("scenario real/C3 scenarios require a real-observation source summary")
    resulting = _apply_patch(source, patch)
    return ScenarioEnvironmentBinding(scenario, task, robot, source, patch, resulting)


def materialize_scenario_mjx_config(binding: ScenarioEnvironmentBinding):
    """Turn a validated binding into the actual MJX config without CLI defaults."""
    return materialize_mjx_config({
        "version": APPLIED_ENVIRONMENT_VERSION,
        "configuration": {
            **binding.resulting_environment,
            "task": binding.task,
            "robot": binding.robot,
        },
        "permitted_differences": {"evaluation_scenario": binding.scenario},
        "cross_body_actuator_mode": "native_actuator_bundle_descriptive",
        "claim_scope": "implementation_bundle_descriptive",
        "actuator_domain_contract": {},
    })


def require_scenario_raw_binding(row: Mapping[str, object]) -> None:
    """Raise unless a raw scenario row carries consistent source-bound provenance."""
    required = {
        "scenario_source_environment", "scenario_source_environment_sha256", "scenario_patch",
        "scenario_resulting_environment_sha256", "scenario_controller_sha256",
        "scenario_contact_estimator_sha256", "scenario_reward_spec_sha256",
    }
    missing = required.difference(row)
    if missing:
        raise ValueError(f"scenario raw row lacks source-bound fields: {sorted(missing)}")
    source = row["scenario_source_environment"]
    if not isinstance(source, Mapping):
        raise ValueError("scenario raw row lacks complete source environment")
    if row["scenario_source_environment_sha256"] != canonical_digest(source):
        raise ValueError("scenario source-environment digest mismatch")
    environment = row.get("mjx_evaluation_environment")
    if not isinstance(environment, Mapping):
        raise ValueError("scenario raw row lacks complete resulting environment")
    if row["scenario_resulting_environment_sha256"] != canonical_digest(environment):
        raise ValueError("scenario resulting-environment digest mismatch")
    if row["scenario_controller_sha256"] != environment.get("deployment_controller_hash"):
        raise ValueError("scenario controller digest mismatch")
    if row["scenario_contact_estimator_sha256"] != environment.get("contact_estimator_hash"):
        raise ValueError("scenario contact-estimator digest mismatch")
    if row["scenario_reward_spec_sha256"] != environment.get("reward_spec_sha256"):
        raise ValueError("scenario reward-spec digest mismatch")
    patch = row["scenario_patch"]
    if not isinstance(patch, Mapping):
        raise ValueError("scenario patch must be serialized")
    scenario = row.get("source_bound_scenario")
    if scenario not in SCENARIO_PATCHES or dict(patch) != SCENARIO_PATCHES[scenario]:
        raise ValueError("scenario raw row has an unknown or mismatched scenario patch")
    if _apply_patch(source, patch) != environment:
        raise ValueError("scenario raw row changed fields outside its declared patch")
    resolved = scenario_contract(str(scenario), environment)
    if row.get("evaluation_scenario_contract") != resolved:
        raise ValueError("scenario resolved scenario contract differs from environment")
    if row.get("evaluation_scenario_contract_sha256") != canonical_digest(resolved):
        raise ValueError("scenario resolved scenario-contract digest mismatch")
    for field in SCENARIO_STOCHASTIC_FIELDS:
        if row.get(field) != environment[field]:
            raise ValueError(f"scenario reported {field} differs from resolved environment")


def require_scenario_rollout_proof(logs: Mapping[str, object], row: Mapping[str, object]) -> None:
    """Require the raw trace to attest the fixed resolved scenario treatment."""
    contract = row.get("evaluation_scenario_contract")
    digest = row.get("evaluation_scenario_contract_sha256")
    if logs.get("evaluation_scenario_contract") != contract:
        raise ValueError("scenario rollout lacks the resolved scenario contract")
    if logs.get("evaluation_scenario_contract_sha256") != digest:
        raise ValueError("scenario rollout scenario-contract digest mismatch")
    for field in SCENARIO_REALIZED_TRACE_FIELDS:
        name = f"scenario_realized_{field}"
        if logs.get(name) != contract[field]:
            raise ValueError(f"scenario rollout realized {field} differs from its contract")


__all__ = [
    "SCENARIO_PATCHABLE_FIELDS", "SCENARIO_CONTRACT_VERSION", "SCENARIO_PATCHES",
    "SCENARIO_STOCHASTIC_FIELDS", "SCENARIO_REALIZED_TRACE_FIELDS", "ScenarioEnvironmentBinding",
    "bind_scenario_environment",
    "scenario_contract", "materialize_scenario_mjx_config", "require_scenario_raw_binding",
    "require_scenario_rollout_proof",
]
