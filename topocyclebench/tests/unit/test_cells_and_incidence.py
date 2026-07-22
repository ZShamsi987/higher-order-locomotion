import numpy as np
import pytest

from topocycle import CellComplex, OrientedEdge, OrientedFace
from topocycle.exceptions import ComplexValidationError
from topocycle.topology import edge_face_incidence, node_edge_incidence, validate_complex


def test_id_normalization_and_orientation():
    complex_ = CellComplex([1, 2, 3], [(1, 2), (2, 3), (3, 1)])
    assert complex_.node_ids == ("1", "2", "3")
    assert complex_.edges[0].key == ("1", "2")


def test_node_edge_incidence(one_cycle):
    b1 = node_edge_incidence(one_cycle).toarray()
    np.testing.assert_array_equal(
        b1,
        np.array([[-1, 0, 1], [1, -1, 0], [0, 1, -1]], dtype=float),
    )


def test_edge_face_orientation(filled_triangle):
    b2 = edge_face_incidence(filled_triangle).toarray()
    np.testing.assert_array_equal(b2[:, 0], np.ones(3))
    reversed_face = CellComplex(
        filled_triangle.nodes,
        filled_triangle.edges,
        [OrientedFace(("a", "b", "c"), orientation=-1)],
    )
    np.testing.assert_array_equal(edge_face_incidence(reversed_face).toarray()[:, 0], -np.ones(3))


def test_boundary_identity(filled_triangle):
    report = validate_complex(filled_triangle)
    assert report.valid
    assert report.boundary_residual == 0


def test_missing_face_boundary_rejected():
    with pytest.raises(ComplexValidationError, match="boundary segments"):
        CellComplex(["a", "b", "c"], [("a", "b"), ("b", "c")], [["a", "b", "c"]])


def test_duplicate_physical_edge_rejected():
    with pytest.raises(ComplexValidationError, match="Duplicate physical edge"):
        CellComplex(["a", "b"], [OrientedEdge("a", "b"), OrientedEdge("b", "a")])


def test_subcomplex_removes_invalid_faces(filled_triangle):
    subcomplex = filled_triangle.subcomplex(active_edges=["a->b", "b->c"])
    assert len(subcomplex.edges) == 2
    assert len(subcomplex.faces) == 0
