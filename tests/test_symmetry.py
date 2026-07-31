import unittest

import numpy as np

from holo.morphology.cell_complex import FULL_FOOT_EDGES
from holo.morphology.homology import default_gait_generator_flows
from holo.morphology.symmetry import (
    QUADRUPED_SYMMETRIES,
    compose,
    permute_edge_signal,
)


class SymmetryTests(unittest.TestCase):
    def test_quadruped_symmetry_operations_are_closed(self) -> None:
        names = {operation.name for operation in QUADRUPED_SYMMETRIES}
        for first in QUADRUPED_SYMMETRIES:
            for second in QUADRUPED_SYMMETRIES:
                self.assertIn(compose(first, second).name, names)

    def test_edge_signal_permutation_preserves_norm_and_is_involutive(self) -> None:
        trot = default_gait_generator_flows(FULL_FOOT_EDGES)["trot"]
        for operation in QUADRUPED_SYMMETRIES:
            permuted = permute_edge_signal(trot, operation)
            restored = permute_edge_signal(permuted, operation)
            self.assertAlmostEqual(
                float(np.linalg.norm(permuted)),
                float(np.linalg.norm(trot)),
            )
            self.assertTrue(np.allclose(restored, trot))


if __name__ == "__main__":
    unittest.main(verbosity=2)
