"""Parameter-shared MAPPO for joint agents with a centralized critic."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class MAPPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.005
    maximum_gradient_norm: float = 0.5
    update_epochs: int = 10
    minibatch_size: int = 256


def sample_agent_actions(
    policy: nn.Module,
    observations: torch.Tensor,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return actions and one log-probability per joint agent."""
    distribution = policy.distribution(observations)
    raw_actions = (
        distribution.mean if deterministic else distribution.rsample()
    )
    actions = torch.tanh(raw_actions)
    agent_log_probabilities = (
        distribution.log_prob(raw_actions)
        - torch.log(1.0 - actions.square() + 1e-6)
    )
    return actions, agent_log_probabilities, policy.value(observations)


def evaluate_agent_actions(
    policy: nn.Module,
    observations: torch.Tensor,
    actions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate each joint agent separately under the current policy."""
    clipped_actions = torch.clamp(actions, -1.0 + 1e-6, 1.0 - 1e-6)
    raw_actions = torch.atanh(clipped_actions)
    distribution = policy.distribution(observations)
    agent_log_probabilities = (
        distribution.log_prob(raw_actions)
        - torch.log(1.0 - clipped_actions.square() + 1e-6)
    )
    agent_entropies = distribution.entropy()
    return (
        agent_log_probabilities,
        agent_entropies,
        policy.value(observations),
    )


class MAPPO:
    """MAPPO with a shared team advantage and per-agent PPO ratios."""

    def __init__(
        self,
        policy: nn.Module,
        config: MAPPOConfig = MAPPOConfig(),
    ) -> None:
        self.policy = policy
        self.config = config
        self.optimizer = torch.optim.Adam(
            policy.parameters(),
            lr=config.learning_rate,
        )

    def update(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        old_agent_log_probabilities: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
    ) -> dict[str, float]:
        if old_agent_log_probabilities.ndim != 2:
            raise ValueError(
                "MAPPO expects [time, agents] log probabilities"
            )
        advantages = (
            advantages - advantages.mean()
        ) / (advantages.std(unbiased=False) + 1e-8)
        indices = torch.arange(observations.shape[0], device=observations.device)
        metrics: dict[str, list[float]] = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approximate_kl": [],
            "clip_fraction": [],
        }

        for _ in range(self.config.update_epochs):
            permutation = indices[torch.randperm(indices.shape[0])]
            for start in range(
                0,
                indices.shape[0],
                self.config.minibatch_size,
            ):
                minibatch = permutation[
                    start : start + self.config.minibatch_size
                ]
                new_logs, entropies, values = evaluate_agent_actions(
                    self.policy,
                    observations[minibatch],
                    actions[minibatch],
                )
                log_ratio = (
                    new_logs
                    - old_agent_log_probabilities[minibatch]
                )
                ratio = torch.exp(log_ratio)
                team_advantages = advantages[minibatch].unsqueeze(-1)
                unclipped = ratio * team_advantages
                clipped = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_ratio,
                    1.0 + self.config.clip_ratio,
                ) * team_advantages
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = 0.5 * (
                    values - returns[minibatch]
                ).square().mean()
                entropy = entropies.mean()
                loss = (
                    policy_loss
                    + self.config.value_coefficient * value_loss
                    - self.config.entropy_coefficient * entropy
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.config.maximum_gradient_norm,
                )
                self.optimizer.step()

                with torch.no_grad():
                    approximate_kl = (
                        (ratio - 1.0) - log_ratio
                    ).mean()
                    clip_fraction = (
                        torch.abs(ratio - 1.0)
                        > self.config.clip_ratio
                    ).float().mean()
                for key, value in (
                    ("policy_loss", policy_loss),
                    ("value_loss", value_loss),
                    ("entropy", entropy),
                    ("approximate_kl", approximate_kl),
                    ("clip_fraction", clip_fraction),
                ):
                    metrics[key].append(float(value.detach()))

        return {
            key: float(np.mean(values))
            for key, values in metrics.items()
        }
