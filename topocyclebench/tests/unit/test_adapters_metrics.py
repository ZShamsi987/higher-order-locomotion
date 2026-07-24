import numpy as np

from topocycle.adapters import QuadrupedGaitAdapter, SyntheticOscillatorAdapter
from topocycle.benchmark.metrics import (
    balanced_classification_accuracy,
    classification_accuracy,
    coordinate_mean_squared_error,
    descriptor_availability,
)
from topocycle.models.results import HarmonicCoordinate


def test_oscillator_generation_is_deterministic():
    adapter = SyntheticOscillatorAdapter(5)
    first = adapter.generate(steps=15, state="random", phase_noise=0.01, seed=8)
    second = adapter.generate(steps=15, state="random", phase_noise=0.01, seed=8)
    np.testing.assert_allclose(first.latent["phases"], second.latent["phases"])
    np.testing.assert_allclose(first.signal_batch().values, second.signal_batch().values)
    assert set(first.labels) == {"random"}


def test_quadruped_all_gaits_and_custom_names():
    adapter = QuadrupedGaitAdapter(["lf", "rf", "lh", "rh"], robot_metadata={"scale": 1.2})
    for gait in ("trot", "pace", "bound", "walk", "trot_to_pace"):
        output = adapter.generate(gait=gait, steps=16, fill_contact_faces=False, seed=2)
        assert output.latent["phases"].shape == (16, 4)
        assert all(snapshot.beta_1 == 3 for snapshot in output.sequence.snapshots)
    assert adapter.metadata()["robot_metadata"]["scale"] == 1.2


def test_contact_faces_and_disabled_leg_rebase():
    adapter = QuadrupedGaitAdapter()
    phases = np.zeros((3, 4))
    contacts = np.ones((3, 4), dtype=bool)
    output = adapter.from_arrays(
        phases,
        contacts,
        disabled_feet={2: ["rear-right"]},
        fill_contact_faces=True,
    )
    assert [snapshot.beta_1 for snapshot in output.sequence.snapshots] == [0, 0, 0]
    assert "nodes_changed" in output.sequence.transitions[1].changes


def test_one_unavailable_foot_keeps_topology_and_masks_incident_edges():
    adapter = QuadrupedGaitAdapter()
    output = adapter.generate(
        gait="pace",
        steps=4,
        fill_contact_faces=False,
        unavailable_feet=["rear-right"],
    )
    assert all(snapshot.beta_1 == 3 for snapshot in output.sequence.snapshots)
    assert not output.sequence.topology_changed
    for snapshot in output.sequence.snapshots:
        observed_by_id = dict(
            zip(snapshot.complex.edge_ids, snapshot.observation_mask.observed, strict=True)
        )
        assert all(
            observed == ("rear-right" not in edge_id)
            for edge_id, observed in observed_by_id.items()
        )


def test_basic_metrics_keep_undefined_results():
    results = [HarmonicCoordinate([1], True), HarmonicCoordinate([np.nan], False)]
    assert descriptor_availability(results) == 0.5
    assert coordinate_mean_squared_error([1, 2], [1, 4]) == 2.0
    assert np.isnan(coordinate_mean_squared_error([1], [1, 2]))
    assert classification_accuracy(["a", "b"], ["a", "a"]) == 0.5
    assert balanced_classification_accuracy(["a", "a", "b"], ["a", "b", "b"]) == 0.75
