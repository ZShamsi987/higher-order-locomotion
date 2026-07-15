import unittest

import numpy as np
import torch

from holo.rl.mappo import (
    MAPPO,
    MAPPOConfig,
    sample_agent_actions,
)
from holo.rl.ppo import GaussianActorCritic


class MAPPOTests(unittest.TestCase):
    def test_preserves_one_log_probability_per_agent(self) -> None:
        policy = GaussianActorCritic(7, 3)
        observations = torch.randn(5, 7)
        actions, agent_logs, values = sample_agent_actions(
            policy,
            observations,
        )
        self.assertEqual(actions.shape, (5, 3))
        self.assertEqual(agent_logs.shape, (5, 3))
        self.assertEqual(values.shape, (5,))

    def test_update_is_finite_and_changes_parameters(self) -> None:
        torch.manual_seed(9)
        policy = GaussianActorCritic(7, 3)
        trainer = MAPPO(
            policy,
            MAPPOConfig(update_epochs=2, minibatch_size=8),
        )
        observations = torch.randn(16, 7)
        with torch.no_grad():
            actions, logs, _ = sample_agent_actions(
                policy,
                observations,
            )
        before = [
            parameter.detach().clone()
            for parameter in policy.parameters()
        ]
        metrics = trainer.update(
            observations,
            actions,
            logs,
            returns=torch.randn(16),
            advantages=torch.randn(16),
        )
        self.assertTrue(all(np.isfinite(x) for x in metrics.values()))
        self.assertTrue(
            any(
                not torch.allclose(old, new)
                for old, new in zip(before, policy.parameters())
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
