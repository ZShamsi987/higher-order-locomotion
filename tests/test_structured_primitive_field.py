import numpy as np
import pytest

from holo.policies.structured_primitive import (
    StructuredPrimitiveFieldSpec,
    append_structured_primitive_field,
)


def _spec():
    values = np.arange(4 * 12 * 2, dtype=float).reshape(4, 12, 2) / 100.
    return StructuredPrimitiveFieldSpec(
        values=tuple(tuple(tuple(row) for row in primitive) for primitive in values)
    )


def test_optional_field_preserves_existing_primitive_embedding_prefix() -> None:
    observation = np.arange(12 * 16, dtype=np.float32).reshape(12, 16)
    result = append_structured_primitive_field(observation, 2, .5, _spec())
    np.testing.assert_array_equal(result[:, :16], observation)
    np.testing.assert_allclose(result[:, 16:], np.asarray(_spec().values[2]) * .5)


def test_structured_field_is_versioned_and_rejects_bad_shape() -> None:
    assert len(_spec().digest()) == 64
    with pytest.raises(ValueError, match="shape"):
        StructuredPrimitiveFieldSpec(values=(((1.,),),))
