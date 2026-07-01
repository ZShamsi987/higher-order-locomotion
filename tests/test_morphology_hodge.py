import unittest

import numpy as np

from holo.morphology.cell_complex import make_one_leg_limb_complex, make_support_polygon_complex
from holo.morphology.hodge_ops import (
    hodge_laplacians,
    verify_boundary_of_boundary_is_zero,
)
from holo.morphology.morphology_graph import MorphologyGraph


class MorphologyAndHodgeTests(unittest.TestCase):
    def test_full_graph_contains_joints_links_feet_and_diagonals(self) -> None:
        morphology = MorphologyGraph()
        node_types = {
            data["node_type"] for _, data in morphology.graph.nodes(data=True)
        }
        self.assertTrue({"trunk", "joint", "link", "foot"} <= node_types)
        self.assertIn(("FL_foot", "RR_foot"), morphology.diagonal_edges)

    def test_joint_only_subgraph_preserves_old_gnn_contract(self) -> None:
        morphology = MorphologyGraph(include_links=False, include_feet=False)
        subgraph = morphology.actuated_joint_subgraph()
        self.assertEqual(len(subgraph.nodes), 13)
        self.assertIn(("trunk", "FL_hip_joint"), subgraph.edges)

    def test_one_leg_complex_has_valid_hodge_laplacians(self) -> None:
        complex_ = make_one_leg_limb_complex()
        b1 = complex_.incidence_b1()
        b2 = complex_.incidence_b2()
        laplacians = hodge_laplacians(b1, b2)
        self.assertEqual(b1.shape, (4, 4))
        self.assertEqual(b2.shape, (4, 1))
        self.assertTrue(verify_boundary_of_boundary_is_zero(b1, b2))
        self.assertTrue(np.allclose(laplacians.l1, laplacians.l1.T))

    def test_support_polygon_orientation_is_independent_of_contact_order(self) -> None:
        first = make_support_polygon_complex(("RR", "FL", "FR"))
        second = make_support_polygon_complex({"FR": True, "RR": True, "FL": True})
        self.assertEqual(first.nodes, second.nodes)
        self.assertEqual(first.faces, second.faces)
        self.assertTrue(np.array_equal(first.incidence_b2(), second.incidence_b2()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
