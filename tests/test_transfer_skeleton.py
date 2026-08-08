import unittest

from holo.morphology.robot_registry import get_robot, shared_quadruped_skeleton


class TransferSkeletonTests(unittest.TestCase):
    def test_go2_and_anymal_share_combinatorial_skeleton(self) -> None:
        go2 = get_robot("go2")
        anymal = get_robot("anymal_c")

        self.assertEqual(go2.foot_names, shared_quadruped_skeleton())
        self.assertEqual(anymal.foot_names, shared_quadruped_skeleton())
        self.assertEqual(go2.joint_types, anymal.joint_types)
        self.assertEqual(
            go2.open_gait_betti_numbers(),
            anymal.open_gait_betti_numbers(),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
