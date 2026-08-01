import unittest
from math import pi
from pathlib import Path

import torch
import numpy as np

from holo.policies.cpg_baseline import (
    CPGConfig,
    CPGLocomotionBaseline,
    build_cpg_baseline,
)
from holo.policies.joint_type_policy import JOINT_NAMES
from holo.policies.cpg_spec import LEG_PHASE_OFFSETS, cpg_action_numpy


class CPGBaselineTests(unittest.TestCase):
    def test_trot_and_pace_have_different_phase_pairings(self) -> None:
        observations = torch.zeros(1, 12, 14)
        quarter_period = torch.tensor([1.0 / (4.0 * 1.5)])
        trot = build_cpg_baseline("trot")
        pace = build_cpg_baseline("pace")

        trot_actions = trot.actor_means(observations, quarter_period)[0]
        pace_actions = pace.actor_means(observations, quarter_period)[0]

        fl_thigh = JOINT_NAMES.index("FL_thigh_joint")
        rr_thigh = JOINT_NAMES.index("RR_thigh_joint")
        rl_thigh = JOINT_NAMES.index("RL_thigh_joint")

        self.assertAlmostEqual(
            float(trot_actions[fl_thigh]),
            float(trot_actions[rr_thigh]),
            places=6,
        )
        self.assertAlmostEqual(
            float(pace_actions[fl_thigh]),
            float(pace_actions[rl_thigh]),
            places=6,
        )

    def test_policy_compatible_methods(self) -> None:
        baseline = CPGLocomotionBaseline(CPGConfig(gait="pace", phase_offset=pi / 4.0))
        observations = torch.zeros(4, 12, 14)
        times = torch.linspace(0.0, 0.2, 4)
        means = baseline.actor_means(observations, times)
        distribution = baseline.distribution(observations, times)
        value = baseline.value(observations)

        self.assertEqual(means.shape, (4, 12))
        self.assertEqual(distribution.mean.shape, (4, 12))
        self.assertEqual(value.shape, (4,))
        self.assertTrue(torch.all(means <= 1.0))
        self.assertTrue(torch.all(means >= -1.0))

    def test_time_broadcasts_over_vectorized_rollouts(self) -> None:
        baseline = build_cpg_baseline("trot")
        observations = torch.zeros(5, 3, 12, 14)
        times = torch.linspace(0.0, 0.2, 5)
        means = baseline.actor_means(observations, times)
        self.assertEqual(means.shape, (5, 3, 12))

    def test_torch_cpg_matches_framework_neutral_generator(self) -> None:
        time = 0.137
        frequency = 2.0
        amplitude = 1.2
        baseline = build_cpg_baseline(
            "bound", frequency_hz=frequency, amplitude_scale=amplitude
        )
        torch_action = baseline.actor_means(
            torch.zeros(1, 12, 14), torch.tensor([time])
        )[0].detach().numpy()
        reference = cpg_action_numpy(
            2.0 * pi * frequency * time,
            LEG_PHASE_OFFSETS["bound"],
            amplitude_scale=amplitude,
        )
        np.testing.assert_allclose(torch_action, reference, atol=2e-6)

        mjx_source = Path("holo/sim/mjx_velocity_env.py").read_text()
        for name in ("_cpg_part_phase", "_cpg_part_amplitude", "_cpg_joint_sign"):
            self.assertIn(name, mjx_source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
