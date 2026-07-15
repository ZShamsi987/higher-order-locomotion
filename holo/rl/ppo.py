# Readable PyTorch PPO for small CPU tasks; GPU-scale training uses Brax PPO.
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


def build_mlp(
    input_dimension: int,
    hidden_dimensions: tuple[int, ...],
    output_dimension: int,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    current_dimension = input_dimension
    for hidden_dimension in hidden_dimensions:
        layers.extend(
            (
                nn.Linear(current_dimension, hidden_dimension),
                nn.Tanh(),
            )
        )
        current_dimension = hidden_dimension
    layers.append(nn.Linear(current_dimension, output_dimension))
    return nn.Sequential(*layers)


class GaussianActorCritic(nn.Module):
    """Feedforward squashed-Gaussian actor and scalar critic."""

    def __init__(
        self,
        observation_dimension: int,
        action_dimension: int,
        hidden_dimensions: tuple[int, ...] = (64, 64),
    ) -> None:
        super().__init__()
        self.actor = build_mlp(
            observation_dimension,
            hidden_dimensions,
            action_dimension,
        )
        self.critic = build_mlp(
            observation_dimension,
            hidden_dimensions,
            1,
        )
        self.log_standard_deviation = nn.Parameter(
            torch.full((action_dimension,), -0.5)
        )

        self.apply(self._initialize_layer)
        actor_output = self.actor[-1]
        assert isinstance(actor_output, nn.Linear)
        nn.init.normal_(actor_output.weight, mean=0.0, std=0.01)
        nn.init.zeros_(actor_output.bias)

    @staticmethod
    def _initialize_layer(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2.0))
            nn.init.zeros_(module.bias)

    def distribution(self, observations: torch.Tensor) -> Normal:
        mean = self.actor(observations)
        standard_deviation = torch.exp(
            torch.clamp(self.log_standard_deviation, -5.0, 1.0)
        )
        return Normal(mean, standard_deviation)

    def value(self, observations: torch.Tensor) -> torch.Tensor:
        return self.critic(observations).squeeze(-1)

    def act(
        self,
        observations: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self.distribution(observations)
        raw_actions = (
            distribution.mean
            if deterministic
            else distribution.rsample()
        )
        actions = torch.tanh(raw_actions)
        log_probabilities = self._squashed_log_probability(
            distribution,
            raw_actions,
            actions,
        )
        return actions, log_probabilities, self.value(observations)

    def evaluate_actions(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        clipped_actions = torch.clamp(
            actions,
            -1.0 + 1e-6,
            1.0 - 1e-6,
        )
        raw_actions = torch.atanh(clipped_actions)
        distribution = self.distribution(observations)
        log_probabilities = self._squashed_log_probability(
            distribution,
            raw_actions,
            clipped_actions,
        )
        entropy = distribution.entropy().sum(dim=-1)
        return log_probabilities, entropy, self.value(observations)

    @staticmethod
    def _squashed_log_probability(
        distribution: Normal,
        raw_actions: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        gaussian_log_probability = distribution.log_prob(
            raw_actions
        ).sum(dim=-1)
        squash_correction = torch.log(
            1.0 - actions.pow(2) + 1e-6
        ).sum(dim=-1)
        return gaussian_log_probability - squash_correction


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.005
    maximum_gradient_norm: float = 0.5
    update_epochs: int = 10
    minibatch_size: int = 256


class PPO:
    def __init__(
        self,
        policy: GaussianActorCritic,
        config: PPOConfig = PPOConfig(),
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
        old_log_probabilities: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
    ) -> dict[str, float]:
        named_inputs = {
            "observations": observations,
            "actions": actions,
            "old_log_probabilities": old_log_probabilities,
            "returns": returns,
            "advantages": advantages,
        }
        invalid = [
            name for name, value in named_inputs.items()
            if value.numel() == 0 or not bool(torch.isfinite(value).all())
        ]
        if invalid:
            raise FloatingPointError(
                "PPO update received empty or non-finite tensors: "
                + ", ".join(invalid)
            )
        advantages = (
            advantages - advantages.mean()
        ) / (advantages.std(unbiased=False) + 1e-8)
        batch_size = observations.shape[0]
        indices = torch.arange(batch_size, device=observations.device)
        metrics: dict[str, list[float]] = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approximate_kl": [],
            "clip_fraction": [],
        }

        for _ in range(self.config.update_epochs):
            permutation = indices[torch.randperm(batch_size)]
            for start in range(0, batch_size, self.config.minibatch_size):
                minibatch_indices = permutation[
                    start : start + self.config.minibatch_size
                ]
                new_log_probabilities, entropy, values = (
                    self.policy.evaluate_actions(
                        observations[minibatch_indices],
                        actions[minibatch_indices],
                    )
                )
                log_ratio = (
                    new_log_probabilities
                    - old_log_probabilities[minibatch_indices]
                )
                ratio = torch.exp(log_ratio)
                minibatch_advantages = advantages[minibatch_indices]

                unclipped_objective = ratio * minibatch_advantages
                clipped_objective = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_ratio,
                    1.0 + self.config.clip_ratio,
                ) * minibatch_advantages
                policy_loss = -torch.minimum(
                    unclipped_objective,
                    clipped_objective,
                ).mean()
                value_loss = 0.5 * (
                    values - returns[minibatch_indices]
                ).pow(2).mean()
                entropy_mean = entropy.mean()
                loss = (
                    policy_loss
                    + self.config.value_coefficient * value_loss
                    - self.config.entropy_coefficient * entropy_mean
                )

                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(
                        "PPO loss became non-finite before the optimizer step"
                    )

                self.optimizer.zero_grad()
                loss.backward()
                gradient_norm = nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.config.maximum_gradient_norm,
                    error_if_nonfinite=True,
                )
                self.optimizer.step()

                if not bool(torch.isfinite(gradient_norm)) or any(
                    not bool(torch.isfinite(parameter).all())
                    for parameter in self.policy.parameters()
                ):
                    raise FloatingPointError(
                        "PPO optimizer produced non-finite parameters"
                    )

                with torch.no_grad():
                    approximate_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = (
                        (torch.abs(ratio - 1.0) > self.config.clip_ratio)
                        .float()
                        .mean()
                    )

                metrics["policy_loss"].append(
                    policy_loss.detach().item()
                )
                metrics["value_loss"].append(
                    value_loss.detach().item()
                )
                metrics["entropy"].append(
                    entropy_mean.detach().item()
                )
                metrics["approximate_kl"].append(
                    approximate_kl.detach().item()
                )
                metrics["clip_fraction"].append(
                    clip_fraction.detach().item()
                )

        return {
            key: float(np.mean(values))
            for key, values in metrics.items()
        }


def generalized_advantage_estimate(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    *,
    terminations: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE while distinguishing trace boundaries from terminals.

    ``dones`` stops the lambda trace for both termination and time-limit
    truncation.  ``terminations`` controls value bootstrapping: a truncation
    bootstraps from its terminal observation, while a true terminal state does
    not. If it is omitted, every done is treated as terminal.
    """
    shapes = {rewards.shape, values.shape, next_values.shape, dones.shape}
    if terminations is not None:
        shapes.add(terminations.shape)
    if len(shapes) != 1:
        raise ValueError("GAE tensors must have identical shapes")
    if rewards.shape[0] == 0:
        raise ValueError("GAE requires at least one transition")
    if not 0.0 <= gamma <= 1.0 or not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gamma and gae_lambda must lie in [0, 1]")
    for name, tensor in {
        "rewards": rewards,
        "values": values,
        "next_values": next_values,
        "dones": dones,
        "terminations": terminations,
    }.items():
        if tensor is not None and not bool(torch.isfinite(tensor).all()):
            raise FloatingPointError(f"GAE received non-finite {name}")

    terminal_mask = dones if terminations is None else terminations
    advantages = torch.zeros_like(rewards)
    next_advantage = torch.zeros_like(rewards[0])

    for step in reversed(range(rewards.shape[0])):
        trace_continuation = 1.0 - dones[step]
        bootstrap_continuation = 1.0 - terminal_mask[step]
        delta = (
            rewards[step]
            + gamma * next_values[step] * bootstrap_continuation
            - values[step]
        )
        next_advantage = (
            delta
            + gamma
            * gae_lambda
            * trace_continuation
            * next_advantage
        )
        advantages[step] = next_advantage

    returns = advantages + values
    return advantages, returns
