from pathlib import Path

import numpy as np

from holo.sim.motor_envelope import effective_torque_limits
from holo.sim.domain_randomization import actuator_force_limits_from_range
from holo.sim.robot_model import get_simulation_robot


def test_weak_motor_scales_force_limits_not_policy_actions():
    np.testing.assert_allclose(effective_torque_limits(np.full(12, 45.0), 0.8), 36.0)
    source = Path("holo/sim/mjx_velocity_env.py").read_text()
    assert '"actuator_forcerange"' in source
    assert 'physical_action = action * self._canonical_signs * state.info["motor_strength"]' not in source


def test_randomized_force_envelope_uses_actual_actuator_range_not_nominal_limit():
    nominal = np.asarray([[-45.0, 45.0]] * 12)
    weak = actuator_force_limits_from_range(nominal * 0.80)
    strong = actuator_force_limits_from_range(nominal * 1.05)
    # 0.80 nominal is the weak environment's physical limit, hence above the
    # 98% saturation threshold; 0.98 nominal is safely below a 1.05 envelope.
    assert 36.0 >= 0.98 * float(weak[0])
    assert 44.1 < 0.98 * float(strong[0])


def test_go2_hardware_envelope_is_per_joint_and_consumed_by_mjx_feasibility():
    limits = get_simulation_robot("go2").torque_limit_nm
    assert limits == (23.7, 45.43, 45.43) * 4
    source = Path("holo/sim/mjx_velocity_env.py").read_text()
    assert "self.robot_spec.torque_limit_nm" in source
    assert "hardware_torque_feasible" in source
    assert "hardware_torque_headroom_fraction" in source
