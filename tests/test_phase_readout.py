import unittest

from holo.eval.phase_readout import (
    classify_trot_pace,
    least_squares_circulation,
    three_edge_phase_readout,
)
from holo.morphology.cell_complex import FULL_FOOT_EDGES
from holo.morphology.homology import default_gait_generator_flows


class PhaseReadoutTests(unittest.TestCase):
    def test_fixed_least_squares_recovers_clean_generator_coordinates(self) -> None:
        generators = default_gait_generator_flows(FULL_FOOT_EDGES)

        for label in ("trot", "pace"):
            estimate = least_squares_circulation(generators[label], generators)
            self.assertEqual(classify_trot_pace(estimate.coordinates), label)
            self.assertLess(estimate.residual_norm, 1e-8)

    def test_three_edge_readout_matches_clean_fixed_cycles(self) -> None:
        generators = default_gait_generator_flows(FULL_FOOT_EDGES)
        estimate = three_edge_phase_readout(generators["trot"])
        self.assertEqual(classify_trot_pace(estimate.coordinates), "trot")


if __name__ == "__main__":
    unittest.main(verbosity=2)
