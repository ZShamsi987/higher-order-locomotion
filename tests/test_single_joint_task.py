import unittest

import numpy as np
import torch

from holo.paths import GO1_MODEL_PATH
from holo.tasks.single_joint import SingleJointTrackingEnv
from holo.rl.ppo import (
    GaussianActorCritic,
    PPO,
    PPOConfig,
    generalized_advantage_estimate,
)


SIM_MODEL_MISSING = not GO1_MODEL_PATH.exists()


class SingleJointTrackingTests(unittest.TestCase):
    @unittest.skipIf(SIM_MODEL_MISSING, "MuJoCo Go1 model asset is not available")
    def test_environment_shapes_bounds_and_finite_step(self) -> None:
        env = SingleJointTrackingEnv(randomize_phase=False)
        observation, _ = env.reset()
        self.assertEqual(observation.shape, (7,))
        self.assertTrue(np.all(np.isfinite(observation)))

        next_observation, reward, terminated, _, info = env.step([2.0])
        self.assertTrue(np.all(np.isfinite(next_observation)))
        self.assertTrue(np.isfinite(reward))
        self.assertFalse(terminated)
        self.assertGreaterEqual(info["commanded_position"], env.control_lower)
        self.assertLessEqual(info["commanded_position"], env.control_upper)
        self.assertAlmostEqual(info["action"], 1.0)

    def test_reward_prefers_accurate_smooth_tracking(self) -> None:
        good = SingleJointTrackingEnv.reward_components(
            normalized_error=0.0,
            normalized_velocity=0.0,
            action=0.2,
            previous_action=0.2,
        )
        bad = SingleJointTrackingEnv.reward_components(
            normalized_error=1.0,
            normalized_velocity=1.0,
            action=1.0,
            previous_action=-1.0,
        )
        good_reward = (
            good["tracking_reward"]
            - good["smoothness_penalty"]
            - good["velocity_penalty"]
            - good["action_penalty"]
        )
        bad_reward = (
            bad["tracking_reward"]
            - bad["smoothness_penalty"]
            - bad["velocity_penalty"]
            - bad["action_penalty"]
        )
        self.assertGreater(good_reward, bad_reward)

    def test_actor_actions_log_probabilities_and_values(self) -> None:
        policy = GaussianActorCritic(7, 1)
        observations = torch.randn(8, 7)
        actions, log_probabilities, values = policy.act(observations)

        self.assertEqual(actions.shape, (8, 1))
        self.assertEqual(log_probabilities.shape, (8,))
        self.assertEqual(values.shape, (8,))
        self.assertTrue(torch.all(actions >= -1.0))
        self.assertTrue(torch.all(actions <= 1.0))

        evaluated_log_probabilities, entropy, evaluated_values = (
            policy.evaluate_actions(observations, actions)
        )
        self.assertTrue(
            torch.allclose(
                log_probabilities,
                evaluated_log_probabilities,
                atol=1e-4,
            )
        )
        self.assertEqual(entropy.shape, (8,))
        self.assertEqual(evaluated_values.shape, (8,))

    def test_gae_and_ppo_update_are_finite(self) -> None:
        torch.manual_seed(4)
        policy = GaussianActorCritic(7, 1)
        ppo = PPO(
            policy,
            PPOConfig(update_epochs=2, minibatch_size=8),
        )
        observations = torch.randn(16, 7)
        with torch.no_grad():
            actions, log_probabilities, values = policy.act(observations)
        rewards = torch.ones(16)
        next_values = torch.cat((values[1:], torch.zeros(1)))
        dones = torch.zeros(16)
        dones[-1] = 1.0
        advantages, returns = generalized_advantage_estimate(
            rewards,
            values,
            next_values,
            dones,
            gamma=0.99,
            gae_lambda=0.95,
        )

        parameters_before = [
            parameter.detach().clone() for parameter in policy.parameters()
        ]
        metrics = ppo.update(
            observations,
            actions,
            log_probabilities,
            returns,
            advantages,
        )

        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        self.assertTrue(
            any(
                not torch.allclose(before, after)
                for before, after in zip(
                    parameters_before,
                    policy.parameters(),
                )
            )
        )

    def test_gae_supports_vectorized_rollouts(self) -> None:
        rewards = torch.ones(4, 3)
        values = torch.zeros(4, 3)
        next_values = torch.zeros(4, 3)
        dones = torch.zeros(4, 3)
        dones[-1] = 1.0

        advantages, returns = generalized_advantage_estimate(
            rewards,
            values,
            next_values,
            dones,
            gamma=0.9,
            gae_lambda=0.95,
        )

        self.assertEqual(advantages.shape, rewards.shape)
        self.assertEqual(returns.shape, rewards.shape)
        self.assertTrue(torch.all(torch.isfinite(advantages)))

    def test_gae_bootstraps_time_limit_but_breaks_the_trace(self) -> None:
        rewards = torch.tensor([1.0, 100.0])
        values = torch.zeros(2)
        next_values = torch.tensor([5.0, 0.0])
        dones = torch.tensor([1.0, 0.0])
        terminations = torch.zeros(2)

        advantages, _ = generalized_advantage_estimate(
            rewards,
            values,
            next_values,
            dones,
            gamma=0.9,
            gae_lambda=0.95,
            terminations=terminations,
        )

        # The truncated transition bootstraps V(terminal_obs), but the next
        # episode's large reward cannot leak backwards through the done flag.
        self.assertAlmostEqual(float(advantages[0]), 1.0 + 0.9 * 5.0)

    def test_gae_does_not_bootstrap_true_termination(self) -> None:
        advantages, _ = generalized_advantage_estimate(
            rewards=torch.tensor([1.0]),
            values=torch.tensor([0.0]),
            next_values=torch.tensor([99.0]),
            dones=torch.tensor([1.0]),
            gamma=0.9,
            gae_lambda=0.95,
            terminations=torch.tensor([1.0]),
        )
        self.assertEqual(float(advantages[0]), 1.0)

    def test_ppo_rejects_nonfinite_batches_before_mutating_parameters(self) -> None:
        policy = GaussianActorCritic(7, 1)
        ppo = PPO(policy, PPOConfig(update_epochs=1, minibatch_size=2))
        observations = torch.zeros(2, 7)
        actions, log_probabilities, _ = policy.act(observations)
        before = [parameter.detach().clone() for parameter in policy.parameters()]
        with self.assertRaises(FloatingPointError):
            ppo.update(
                observations,
                actions,
                log_probabilities,
                returns=torch.tensor([0.0, float("nan")]),
                advantages=torch.ones(2),
            )
        self.assertTrue(
            all(
                torch.equal(old, current)
                for old, current in zip(before, policy.parameters())
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
