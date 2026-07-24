import numpy as np

from topocycle import (
    ComplexSnapshot,
    DynamicComplexSequence,
    EdgeSignal,
    ObservationMask,
)


def test_dynamic_birth_death_and_cache(one_cycle, filled_triangle):
    sequence = DynamicComplexSequence(
        [
            ComplexSnapshot(one_cycle, 0),
            ComplexSnapshot(filled_triangle, 1),
            ComplexSnapshot(one_cycle, 2),
        ]
    )
    assert [snapshot.beta_1 for snapshot in sequence.snapshots] == [1, 0, 1]
    assert "harmonic_death" in sequence.transitions[0].changes
    assert "harmonic_birth" in sequence.transitions[1].changes
    assert sequence.cache.misses == 2
    assert sequence.cache.hits == 1
    assert sequence.transitions[0].alignment.status == "undefined"


def test_observation_only_change_is_distinguished(one_cycle):
    sequence = DynamicComplexSequence(
        [
            ComplexSnapshot(one_cycle, 0),
            ComplexSnapshot(one_cycle, 1, ObservationMask([True, False, True], one_cycle.edge_ids)),
        ]
    )
    assert sequence.transitions[0].changes == ("topology_unchanged", "observations_changed")
    assert not sequence.topology_changed


def test_sequence_projection_does_not_fill_missing(one_cycle):
    sequence = DynamicComplexSequence(
        [ComplexSnapshot(one_cycle, 0), ComplexSnapshot(one_cycle, 1)]
    )
    signals = [
        EdgeSignal.from_array(one_cycle, [1, 1, 1]),
        EdgeSignal.from_array(one_cycle, [1, np.nan, 1]),
    ]
    result = sequence.project(signals)
    assert result[0].defined
    assert not result[1].defined
    assert result[1].reason == "missing_active_edge_values"


def test_snapshot_serialization_has_reproducibility_metadata(one_cycle):
    sequence = DynamicComplexSequence([ComplexSnapshot(one_cycle, 3.5, metadata={"mode": "x"})])
    value = sequence.to_dict()
    assert value["snapshots"][0]["beta_1"] == 1
    assert value["snapshots"][0]["topology_key"] == one_cycle.topology_key
    assert value["cache"]["entries"] == 1
