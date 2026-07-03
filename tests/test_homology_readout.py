import unittest

import numpy as np

from holo.eval.gait_readout import (
    ContactAdaptiveGaitReader,
    LeastSquaresGaitReader,
    ThreeEdgeGaitReader,
    coherence_edge_signal,
)
from holo.morphology.cell_complex import (
    FULL_FOOT_EDGES,
    TROT_CYCLE,
    active_contact_feet,
    make_homology_aware_foot_complex,
)
from holo.morphology.hodge_ops import (
    hodge_decomposition,
    verify_boundary_of_boundary_is_zero,
)
from holo.morphology.homology import (
    betti_numbers,
    edge_flow_from_cycle,
    project_to_harmonic,
)
from holo.morphology.gait_homology import LEG_PHASE_PATTERNS, PURE_GAIT_NAMES


class HomologyReadoutTests(unittest.TestCase):
    def test_open_and_contact_filled_foot_complex_betti_numbers(self) -> None:
        open_complex = make_homology_aware_foot_complex()
        support_complex = make_homology_aware_foot_complex(("FL", "FR", "RR"))

        self.assertEqual(betti_numbers(open_complex).beta1, 3)
        self.assertEqual(betti_numbers(support_complex).beta1, 2)
        self.assertTrue(
            verify_boundary_of_boundary_is_zero(
                support_complex.incidence_b1(),
                support_complex.incidence_b2(),
            )
        )

    def test_support_face_flow_is_removed_from_harmonic_subspace(self) -> None:
        contacts = ("FL", "FR", "RR")
        complex_ = make_homology_aware_foot_complex(contacts)
        support_flow = edge_flow_from_cycle(
            FULL_FOOT_EDGES,
            active_contact_feet(contacts),
        )
        decomposition = hodge_decomposition(
            complex_.incidence_b1(),
            complex_.incidence_b2(),
            support_flow,
        )

        self.assertTrue(np.allclose(decomposition.curl, support_flow))
        self.assertLess(np.linalg.norm(decomposition.harmonic), 1e-8)
        self.assertLess(np.linalg.norm(project_to_harmonic(complex_, support_flow)), 1e-8)

    def test_coherence_readers_name_all_physical_pure_gaits(self) -> None:
        readers = (
            ContactAdaptiveGaitReader(),
            LeastSquaresGaitReader(),
            ThreeEdgeGaitReader(),
        )
        for gait in PURE_GAIT_NAMES:
            signal = coherence_edge_signal(LEG_PHASE_PATTERNS[gait])
            for reader in readers:
                self.assertEqual(reader.read(signal).prediction, gait)

    def test_default_trot_generator_is_a_cycle(self) -> None:
        complex_ = make_homology_aware_foot_complex()
        trot_flow = edge_flow_from_cycle(FULL_FOOT_EDGES, TROT_CYCLE)
        self.assertTrue(np.allclose(complex_.incidence_b1() @ trot_flow, 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
