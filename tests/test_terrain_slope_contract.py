import numpy as np

from holo.sim.terrain import (
    TERRAIN_HEIGHT_CONTRACT,
    slope_normal,
    terrain_aligned_root_qpos,
    terrain_clearance,
    terrain_height_at,
)


def test_downhill_world_height_drop_is_not_a_fall_when_clearance_is_constant():
    home_height = 0.30
    slope_degrees = -8.0
    downhill_x = 1.0
    normal = slope_normal(slope_degrees)
    trunk = np.asarray(
        [
            downhill_x,
            0.0,
            terrain_height_at(downhill_x, slope_degrees),
        ]
    ) + normal * home_height

    assert trunk[2] < 0.67 * home_height
    assert np.isclose(terrain_clearance(trunk, slope_degrees), home_height)
    assert TERRAIN_HEIGHT_CONTRACT == "slope-plane-clearance-v1"


def test_slope_aligned_root_pose_preserves_terrain_normal_clearance():
    flat_home = np.asarray([0.0, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0])
    for slope_degrees in (-8.0, 8.0):
        aligned = terrain_aligned_root_qpos(flat_home, slope_degrees)
        assert np.isclose(terrain_clearance(aligned[:3], slope_degrees), flat_home[2])
        assert np.isclose(np.linalg.norm(aligned[3:7]), 1.0)
