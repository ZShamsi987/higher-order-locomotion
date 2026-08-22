"""PPO training driver for the actuator-degradation study.

Adds what a generic PPO loop lacks for the healthy/degraded protocol: a fault pair
is drawn once per episode and held fixed for its duration, healthy and degraded
training share one code path with different samplers, every architecture gets the
same step count, seeds, optimiser settings, and critic, and evaluation sweeps only
the held-out fault pairs over the fixed severity grid, deterministically.

No simulator is imported here. The trainer talks to any
:class:`DegradableVectorEnvironment` (MuJoCo Playground, the MJX environment in
:mod:`holo.sim`, or a test stub), so the protocol can be tested on CPU. An
implementation's ``set_torque_scale`` must scale the actuator torque ceilings and
nothing else; zeroing the action, locking the joint, or adding damping are
different interventions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
import torch
from torch import nn

from holo.degradation.actors import BaseActor, PrivilegedCritic
from holo.degradation.faults import (
    DegradationSample,
    DegradationSplit,
    enumerate_evaluation_conditions,
    sample_training_degradation,
)
from holo.degradation.regimes import Regime, RolloutOutcome


@runtime_checkable
class DegradableVectorEnvironment(Protocol):
    """Minimal vectorised environment contract this trainer depends on.

    Implementations must be *vectorised*: every method operates on a batch of
    parallel environments, because PPO at this scale is throughput-bound and a
    per-environment Python loop would dominate the wall clock.
    """

    number_of_environments: int
    observation_dimension: int
    privileged_observation_dimension: int
    action_dimension: int

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(observation, privileged_observation)`` for all environments."""
        ...

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Advance one control step.

        Returns ``(observation, privileged_observation, reward, done, info)``.
        ``info`` must carry ``"fell"`` (bool per environment), ``"commanded_velocity"``
        and ``"realised_velocity"`` so the outcome metrics can be computed without
        the trainer knowing anything about the reward's internals.
        """
        ...

    def set_torque_scale(self, torque_scale: torch.Tensor) -> None:
        """Apply per-actuator torque multipliers, shape ``(environments, actuators)``.

        Must scale torque *ceilings* only. Any other intervention changes what
        the experiment measures.
        """
        ...


@dataclass
class TrainingConfiguration:
    """Hyper-parameters, held identical across every architecture and regime."""

    total_environment_steps: int = 400_000_000
    steps_per_rollout: int = 24
    learning_rate: float = 3e-4
    discount: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.005
    maximum_gradient_norm: float = 0.5
    update_epochs: int = 5
    minibatch_count: int = 4
    # Every architecture is trained on the same seed set so contrasts can be
    # paired seed-wise.
    seeds: tuple[int, ...] = (11, 12, 13)

    def validate(self) -> None:
        if self.total_environment_steps <= 0:
            raise ValueError("total_environment_steps must be positive")
        if self.minibatch_count <= 0:
            raise ValueError("minibatch_count must be positive")
        if not 0.0 < self.discount <= 1.0:
            raise ValueError("discount must lie in (0, 1]")


@dataclass
class RolloutBuffer:
    """Fixed-size on-policy storage for one PPO iteration.

    Stored as flat lists of per-step tensors and stacked once at the end, which
    avoids repeatedly reallocating a growing tensor inside the step loop.
    """

    observations: list[torch.Tensor] = field(default_factory=list)
    privileged: list[torch.Tensor] = field(default_factory=list)
    actions: list[torch.Tensor] = field(default_factory=list)
    log_probabilities: list[torch.Tensor] = field(default_factory=list)
    rewards: list[torch.Tensor] = field(default_factory=list)
    dones: list[torch.Tensor] = field(default_factory=list)
    values: list[torch.Tensor] = field(default_factory=list)

    def append(self, **tensors: torch.Tensor) -> None:
        for name, value in tensors.items():
            getattr(self, name).append(value)

    def clear(self) -> None:
        for name in (
            "observations", "privileged", "actions",
            "log_probabilities", "rewards", "dones", "values",
        ):
            getattr(self, name).clear()

    def stacked(self) -> dict[str, torch.Tensor]:
        return {
            "observations": torch.stack(self.observations),
            "privileged": torch.stack(self.privileged),
            "actions": torch.stack(self.actions),
            "log_probabilities": torch.stack(self.log_probabilities),
            "rewards": torch.stack(self.rewards),
            "dones": torch.stack(self.dones),
            "values": torch.stack(self.values),
        }


def tanh_normal_log_probability(
    mean: torch.Tensor, log_standard_deviation: torch.Tensor, action: torch.Tensor
) -> torch.Tensor:
    """Log-density of a tanh-squashed Gaussian, summed over action dimensions.

    The ``log(1 - tanh(u)^2)`` change-of-variables term is required: without it
    the density is that of the pre-squash Gaussian, the entropy bonus is
    mis-scaled, and the policy gradient is biased near the action bounds where
    tanh saturates, which is where a degraded robot often operates.
    """
    standard_deviation = log_standard_deviation.exp()
    # Invert the squash with a clamp: atanh(+-1) is infinite, and a sampled
    # action can land on the boundary in float32.
    clamped = action.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    pre_squash = torch.atanh(clamped)
    gaussian = (
        -0.5 * ((pre_squash - mean) / standard_deviation) ** 2
        - log_standard_deviation
        - 0.5 * float(np.log(2.0 * np.pi))
    )
    jacobian = torch.log(1.0 - clamped.pow(2) + 1e-6)
    return (gaussian - jacobian).sum(dim=-1)


def generalised_advantage(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    final_value: torch.Tensor,
    *,
    discount: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and bootstrapped returns.

    ``dones`` masks the bootstrap across episode boundaries. Without it value
    estimates leak between episodes, which here means across different fault
    conditions: a healthy episode could be credited with value accrued under a
    dead actuator.
    """
    steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(final_value)
    next_value = final_value
    for index in reversed(range(steps)):
        not_done = 1.0 - dones[index]
        delta = rewards[index] + discount * next_value * not_done - values[index]
        running = delta + discount * gae_lambda * not_done * running
        advantages[index] = running
        next_value = values[index]
    return advantages, advantages + values


class DegradationTrainer:
    """Trains one actor under one regime, following the study protocol."""

    def __init__(
        self,
        actor: BaseActor,
        critic: PrivilegedCritic,
        environment: DegradableVectorEnvironment,
        split: DegradationSplit,
        *,
        regime: Regime,
        configuration: TrainingConfiguration | None = None,
        seed: int = 11,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.environment = environment
        self.split = split
        self.regime = regime
        self.configuration = configuration or TrainingConfiguration()
        self.configuration.validate()
        self.seed = int(seed)

        # One optimiser over both networks: the critic is identical across
        # architectures by design, so it must not be tuned per-actor.
        self.optimizer = torch.optim.Adam(
            list(actor.parameters()) + list(critic.parameters()),
            lr=self.configuration.learning_rate,
        )
        self.generator = np.random.default_rng(seed)
        self.buffer = RolloutBuffer()

    # -- degradation ------------------------------------------------------

    def sample_episode_conditions(self) -> list[DegradationSample]:
        """Draw one fault condition per parallel environment.

        Under the healthy regime every environment is nominal. Under the degraded
        regime each draws independently from the training mixture, so a single
        rollout batch spans healthy, weakened, and dead conditions, which keeps
        the value function from specialising to one severity.
        """
        count = self.environment.number_of_environments
        if self.regime is Regime.HEALTHY:
            return [
                DegradationSample(pair=(0, 1), torque_fractions=(1.0, 1.0), regime_label="healthy")
                for _ in range(count)
            ]
        return [
            sample_training_degradation(self.split.training_pairs, self.generator)
            for _ in range(count)
        ]

    def apply_conditions(self, conditions: Sequence[DegradationSample]) -> None:
        """Push a batch of fault conditions into the environment."""
        scales = np.stack([condition.as_torque_scale_vector() for condition in conditions])
        self.environment.set_torque_scale(torch.from_numpy(scales))

    # -- rollout ----------------------------------------------------------

    def collect_rollout(self) -> dict[str, torch.Tensor]:
        """Run ``steps_per_rollout`` control steps and return stacked tensors."""
        self.buffer.clear()
        self.apply_conditions(self.sample_episode_conditions())
        observation, privileged = self.environment.reset()

        for _ in range(self.configuration.steps_per_rollout):
            with torch.no_grad():
                mean, log_standard_deviation = self.actor(observation)
                noise = torch.randn_like(mean)
                action = torch.tanh(mean + noise * log_standard_deviation.exp())
                log_probability = tanh_normal_log_probability(
                    mean, log_standard_deviation, action
                )
                value = self.critic(privileged)

            next_observation, next_privileged, reward, done, _info = self.environment.step(action)
            self.buffer.append(
                observations=observation,
                privileged=privileged,
                actions=action,
                log_probabilities=log_probability,
                rewards=reward,
                dones=done,
                values=value,
            )
            observation, privileged = next_observation, next_privileged

        with torch.no_grad():
            final_value = self.critic(privileged)

        stacked = self.buffer.stacked()
        advantages, returns = generalised_advantage(
            stacked["rewards"],
            stacked["values"],
            stacked["dones"],
            final_value,
            discount=self.configuration.discount,
            gae_lambda=self.configuration.gae_lambda,
        )
        stacked["advantages"] = advantages
        stacked["returns"] = returns
        return stacked

    # -- update -----------------------------------------------------------

    def update(self, rollout: dict[str, torch.Tensor]) -> dict[str, float]:
        """One PPO update over the collected rollout."""
        configuration = self.configuration
        # Flatten (steps, environments, ...) into a single batch axis.
        flat = {
            name: tensor.reshape(-1, *tensor.shape[2:])
            for name, tensor in rollout.items()
        }
        advantages = flat["advantages"]
        # Normalising advantages stabilises the update scale across regimes:
        # degraded episodes have systematically lower and noisier returns, and
        # without this the effective learning rate would differ between arms.
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        batch_size = advantages.shape[0]
        minibatch_size = max(1, batch_size // configuration.minibatch_count)
        statistics: dict[str, float] = {}

        for _ in range(configuration.update_epochs):
            permutation = torch.randperm(batch_size)
            for start in range(0, batch_size, minibatch_size):
                index = permutation[start : start + minibatch_size]
                mean, log_standard_deviation = self.actor(flat["observations"][index])
                log_probability = tanh_normal_log_probability(
                    mean, log_standard_deviation, flat["actions"][index]
                )
                ratio = (log_probability - flat["log_probabilities"][index]).exp()

                unclipped = ratio * advantages[index]
                clipped = ratio.clamp(
                    1.0 - configuration.clip_ratio, 1.0 + configuration.clip_ratio
                ) * advantages[index]
                policy_loss = -torch.min(unclipped, clipped).mean()

                value_estimate = self.critic(flat["privileged"][index])
                value_loss = (value_estimate - flat["returns"][index]).pow(2).mean()

                # Gaussian differential entropy up to an additive constant;
                # the constant does not affect the gradient.
                entropy = log_standard_deviation.sum(dim=-1).mean()

                loss = (
                    policy_loss
                    + configuration.value_coefficient * value_loss
                    - configuration.entropy_coefficient * entropy
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    configuration.maximum_gradient_norm,
                )
                self.optimizer.step()

                statistics = {
                    "policy_loss": float(policy_loss.item()),
                    "value_loss": float(value_loss.item()),
                    "entropy": float(entropy.item()),
                }
        return statistics


def _latest_per_environment(
    previous: torch.Tensor | None, incoming: torch.Tensor | None, alive: torch.Tensor
) -> torch.Tensor | None:
    """Keep the most recent value from each environment's own live episode.

    Reading the whole batch off the final step would hand a terminated
    environment the velocities of whatever episode replaced it.
    """
    if incoming is None:
        return previous
    incoming = torch.as_tensor(incoming)
    if previous is None:
        return incoming.clone()
    mask = alive.reshape(-1, *([1] * (incoming.dim() - 1)))
    return torch.where(mask, incoming, previous)


def evaluate_held_out(
    actor: BaseActor,
    environment: DegradableVectorEnvironment,
    split: DegradationSplit,
    *,
    architecture: str,
    seed: int,
    training_regime: Regime,
    evaluation_regime: Regime,
    episode_length: int = 1000,
) -> list[RolloutOutcome]:
    """Evaluate deterministically over the held-out fault grid.

    Actions are taken at the distribution mode rather than sampled: exploration
    noise at evaluation time inflates the variance of every reported metric and
    would make seed-paired contrasts noisier for no benefit.

    Under the healthy evaluation regime the grid is ignored and a single nominal
    condition is used, because there is no fault to sweep.
    """
    conditions = (
        enumerate_evaluation_conditions(split.held_out_pairs)
        if evaluation_regime is Regime.DEGRADED
        else [
            DegradationSample(pair=(0, 1), torque_fractions=(1.0, 1.0), regime_label="healthy")
        ]
    )

    outcomes: list[RolloutOutcome] = []
    for condition in conditions:
        scale = torch.from_numpy(
            np.repeat(
                condition.as_torque_scale_vector()[None, :],
                environment.number_of_environments,
                axis=0,
            )
        )
        environment.set_torque_scale(scale)
        observation, _privileged = environment.reset()

        total_reward = torch.zeros(environment.number_of_environments)
        fell = torch.zeros(environment.number_of_environments, dtype=torch.bool)
        # A terminated environment is masked out for the rest of the horizon.
        # Otherwise an auto-resetting vectorised environment keeps adding reward
        # from later episodes, so `episode_return` becomes a multi-episode sum and
        # `fell` means "fell at least once in `episode_length` steps" rather than
        # "this episode ended in a fall". Both errors depend on the architecture
        # (a policy that falls early banks more replacement episodes), so they do
        # not average out across the comparison.
        alive = torch.ones(environment.number_of_environments, dtype=torch.bool)
        commanded = realised = None

        with torch.no_grad():
            for _ in range(episode_length):
                action = actor.act(observation, deterministic=True)
                observation, _privileged, reward, done, info = environment.step(action)
                total_reward += torch.as_tensor(reward) * alive.to(total_reward.dtype)
                fell |= torch.as_tensor(info.get("fell", False)).bool() & alive
                commanded = _latest_per_environment(
                    commanded, info.get("commanded_velocity"), alive
                )
                realised = _latest_per_environment(
                    realised, info.get("realised_velocity"), alive
                )
                alive &= ~torch.as_tensor(done).bool()
                if not bool(alive.any()):
                    break

        for environment_index in range(environment.number_of_environments):
            outcomes.append(
                RolloutOutcome(
                    architecture=architecture,
                    seed=seed,
                    training_regime=training_regime,
                    evaluation_regime=evaluation_regime,
                    episode_return=float(total_reward[environment_index].item()),
                    fell=bool(fell[environment_index].item()),
                    commanded_velocity=tuple(
                        float(v) for v in (commanded[environment_index] if commanded is not None else (0.0,))
                    ),
                    realised_velocity=tuple(
                        float(v) for v in (realised[environment_index] if realised is not None else (0.0,))
                    ),
                    actuator_pair=condition.pair,
                    torque_fractions=condition.torque_fractions,
                )
            )
    return outcomes


__all__ = [
    "DegradableVectorEnvironment",
    "DegradationTrainer",
    "RolloutBuffer",
    "TrainingConfiguration",
    "evaluate_held_out",
    "generalised_advantage",
    "tanh_normal_log_probability",
]
