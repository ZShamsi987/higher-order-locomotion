import numpy as np
import pytest

from topocycle import EdgeSignal
from topocycle.descriptors.missing import apply_vector_policy, interpolate_batch
from topocycle.exceptions import SignalValidationError


def test_reversed_mapping_negates_value(one_cycle):
    signal = EdgeSignal.from_mapping({("b", "a"): 2.5, ("b", "c"): 1, ("c", "a"): 3})
    np.testing.assert_allclose(signal.to_array(one_cycle), [-2.5, 1, 3])


@pytest.mark.parametrize(
    ("policy", "expected", "defined"),
    [
        ("drop_sample", None, False),
        ("zero_fill", [1, 0, 3], True),
        ("last_value", [1, 2, 3], True),
        ("masked_least_squares", [1, np.nan, 3], True),
    ],
)
def test_vector_missing_policies(policy, expected, defined):
    result, _ = apply_vector_policy([1, np.nan, 3], policy, previous=[1, 2, 3])
    assert (result is not None) is defined
    if expected is not None:
        np.testing.assert_allclose(result, expected, equal_nan=True)


def test_error_policy_raises():
    with pytest.raises(SignalValidationError):
        apply_vector_policy([1, np.nan], "error")


def test_domain_callback_policy():
    result, action = apply_vector_policy(
        [1, np.nan, 3],
        "domain_callback",
        callback=lambda values, observed: np.where(observed, values, 7),
    )
    np.testing.assert_allclose(result, [1, 7, 3])
    assert action == "domain_callback_filled"


def test_linear_interpolation_without_extrapolation():
    values = interpolate_batch([[np.nan, 1], [1, np.nan], [3, 5], [np.nan, np.nan]])
    np.testing.assert_allclose(values[:, 0], [np.nan, 1, 3, np.nan], equal_nan=True)
    np.testing.assert_allclose(values[:, 1], [1, 3, 5, np.nan], equal_nan=True)
