from topocycle.adapters import QuadrupedGaitAdapter
from topocycle.topology import first_betti_number


def test_fixed_fixture_invariants(one_cycle, filled_triangle, two_cycles, quadruped_k4):
    assert [
        first_betti_number(one_cycle),
        first_betti_number(filled_triangle),
        first_betti_number(two_cycles),
        first_betti_number(quadruped_k4),
    ] == [1, 0, 2, 3]


def test_contact_mode_transition_regression():
    output = QuadrupedGaitAdapter().generate(
        gait="trot_to_pace", steps=20, cycles=2, fill_contact_faces=True, seed=11
    )
    assert len(output.sequence.transitions) == 19
    assert output.sequence.topology_changed
    assert set(snapshot.beta_1 for snapshot in output.sequence.snapshots) <= {0, 1, 2, 3}


def test_disabled_leg_transition_regression():
    schedule = {index: ["rear-right"] for index in range(10, 20)}
    output = QuadrupedGaitAdapter().generate(
        gait="trot", steps=20, fill_contact_faces=False, disabled_feet=schedule
    )
    assert output.sequence.snapshots[9].beta_1 == 3
    assert output.sequence.snapshots[10].beta_1 == 1
    transition = output.sequence.transitions[9]
    assert "harmonic_death" in transition.changes
    assert transition.alignment.status == "undefined"
