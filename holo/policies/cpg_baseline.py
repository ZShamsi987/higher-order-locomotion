"""Hand-coded central-pattern-generator baseline for gait control comparisons.

The baseline exposes the same high-level policy methods as the learned
locomotion actor-critics: ``actor_means``, ``distribution``, ``value``, and
``forward``. It is deterministic by construction, with a small Gaussian wrapper
for code paths that expect a stochastic policy object.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from math import pi

import torch
from torch import nn
from torch.distributions import Normal

from holo.policies.joint_type_policy import JOINT_NAMES
from holo.policies.cpg_spec import (
    LEG_PHASE_OFFSETS,
    PART_AMPLITUDES,
    PART_PHASE_OFFSETS,
    SIDE_SIGNS,
)


@dataclass(frozen=True)
class CPGConfig:
    gait: str = "trot"
    frequency_hz: float = 1.5
    amplitude_scale: float = 1.0
    phase_offset: float = 0.0
    action_std: float = 0.05


def available_gaits() -> tuple[str, ...]:
    return tuple(LEG_PHASE_OFFSETS)


def _parse_joint(joint_name: str) -> tuple[str, str]:
    leg, part, _suffix = joint_name.split("_", maxsplit=2)
    return leg, part


class CoupledOscillatorCPG(nn.Module):
    """A hand-coded quadruped CPG producing normalized joint targets."""

    def __init__(self, config: CPGConfig = CPGConfig()) -> None:
        super().__init__()
        if config.gait not in LEG_PHASE_OFFSETS:
            raise ValueError(
                f"unknown gait {config.gait!r}; options: {available_gaits()}"
            )
        if config.frequency_hz <= 0.0:
            raise ValueError("frequency_hz must be positive")
        if config.action_std <= 0.0:
            raise ValueError("action_std must be positive")
        self.config = config

    def actions(
        self,
        times: torch.Tensor,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        times = times.to(device=device, dtype=dtype)
        base_phase = (
            2.0 * pi * self.config.frequency_hz * times
            + self.config.phase_offset
        )

        actions = []
        for joint_name in JOINT_NAMES:
            leg, part = _parse_joint(joint_name)
            phase = (
                base_phase
                + LEG_PHASE_OFFSETS[self.config.gait][leg]
                + PART_PHASE_OFFSETS[part]
            )
            amplitude = self.config.amplitude_scale * PART_AMPLITUDES[part]
            sign = SIDE_SIGNS[leg] if part == "hip" else 1.0
            actions.append(sign * amplitude * torch.sin(phase))

        return torch.stack(actions, dim=-1).clamp(-1.0, 1.0)


class CPGLocomotionBaseline(nn.Module):
    """Policy-compatible CPG baseline for trot/pace control comparisons."""

    def __init__(
        self,
        config: CPGConfig = CPGConfig(),
        observation_dimension: int = 14,
    ) -> None:
        super().__init__()
        self.config = config
        self.observation_dimension = observation_dimension
        self.generator = CoupledOscillatorCPG(config)
        self.log_standard_deviation = nn.Parameter(
            torch.full((len(JOINT_NAMES),), math.log(config.action_std))
        )

    def _times(
        self,
        observations: torch.Tensor,
        times: torch.Tensor | float | None,
    ) -> torch.Tensor:
        batch_shape = observations.shape[:-2]
        if times is None:
            return observations.new_zeros(batch_shape)
        if not torch.is_tensor(times):
            times = torch.as_tensor(
                times,
                dtype=observations.dtype,
                device=observations.device,
            )
        times = times.to(dtype=observations.dtype, device=observations.device)
        if times.ndim < len(batch_shape):
            times = times.reshape(
                *times.shape,
                *([1] * (len(batch_shape) - times.ndim)),
            )
        return torch.broadcast_to(times, batch_shape)

    def actor_means(
        self,
        observations: torch.Tensor,
        times: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        phase_times = self._times(observations, times)
        return self.generator.actions(
            phase_times,
            dtype=observations.dtype,
            device=observations.device,
        )

    def distribution(
        self,
        observations: torch.Tensor,
        times: torch.Tensor | float | None = None,
    ) -> Normal:
        standard_deviation = torch.exp(
            torch.clamp(self.log_standard_deviation, -7.0, 0.0)
        )
        return Normal(self.actor_means(observations, times), standard_deviation)

    def value(self, observations: torch.Tensor) -> torch.Tensor:
        return observations.new_zeros(observations.shape[:-2])

    def forward(
        self,
        observations: torch.Tensor,
        times: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        return self.actor_means(observations, times)


def build_cpg_baseline(
    gait: str = "trot",
    observation_dimension: int = 14,
    **config_overrides: object,
) -> CPGLocomotionBaseline:
    config = CPGConfig(gait=gait, **config_overrides)
    return CPGLocomotionBaseline(
        config=config,
        observation_dimension=observation_dimension,
    )


__all__ = [
    "CPGConfig",
    "CPGLocomotionBaseline",
    "CoupledOscillatorCPG",
    "available_gaits",
    "build_cpg_baseline",
]
