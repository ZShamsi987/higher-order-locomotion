"""Structural checks for the procedural terrain profiles."""

import numpy as np
import mujoco
import pytest

from holo.sim.robot_model import get_simulation_robot
from holo.sim.terrain import (
    PROCEDURAL_TERRAIN_CONTRACT,
    TERRAIN_PROFILES,
    MJX_HEIGHTFIELD_SPHERE_MARGIN_M,
    applied_terrain,
    compile_terrain_model,
    terrain_height_at_xy_numpy,
)


def test_five_profiles_are_named_and_sand_is_disclosed_as_a_proxy() -> None:
    assert tuple(TERRAIN_PROFILES) == ("flat", "sand", "rocks", "hills", "steps")
    sand = TERRAIN_PROFILES["sand"]
    assert "proxy" in sand.display_name.lower()
    assert "not granular" in sand.description.lower()


def test_heightfields_and_digests_are_seed_deterministic() -> None:
    for profile in TERRAIN_PROFILES:
        first = applied_terrain(profile, seed=7)
        second = applied_terrain(profile, seed=7)
        assert first.digest == second.digest
        assert np.array_equal(first.normalized_heights, second.normalized_heights)
        assert first.payload()["contract"] == PROCEDURAL_TERRAIN_CONTRACT
        assert np.all((first.normalized_heights >= 0.0) & (first.normalized_heights <= 1.0))
    assert applied_terrain("rocks", seed=7).digest != applied_terrain(
        "rocks", seed=8
    ).digest


def test_compiled_profiles_preserve_home_height_at_the_center() -> None:
    model_path = get_simulation_robot("go2").model_path
    for profile in TERRAIN_PROFILES:
        model, terrain = compile_terrain_model(
            model_path, profile_name=profile, seed=11
        )
        assert model.ngeom > 0
        assert model.nhfield == (0 if profile == "flat" else 1)
        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        assert model.geom_matid[floor_id] == -1
        assert np.allclose(model.geom_rgba[floor_id], TERRAIN_PROFILES[profile].rgba)
        assert model.geom_rgba[floor_id, 3] == 1.0
        assert np.isclose(terrain_height_at_xy_numpy(terrain, 0.0, 0.0), 0.0)
        if profile != "flat":
            sphere_ids = np.flatnonzero(
                model.geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE)
            )
            assert np.all(
                model.geom_margin[sphere_ids]
                == MJX_HEIGHTFIELD_SPHERE_MARGIN_M
            )
            assert np.all(model.geom_gap[sphere_ids] == 0.0)

    assert len({TERRAIN_PROFILES[name].rgba for name in TERRAIN_PROFILES}) == 5


def test_heightfields_convert_to_mjx_without_margin_gap_failure() -> None:
    mjcf = pytest.importorskip("brax.io.mjcf")
    model_path = get_simulation_robot("go2").model_path
    for profile in ("sand", "rocks", "hills", "steps"):
        model, _terrain = compile_terrain_model(
            model_path, profile_name=profile, seed=11
        )
        # Exercise the full MuJoCo-to-MJX conversion, where margin/gap errors surface.
        assert mjcf.load_model(model).ngeom == model.ngeom
