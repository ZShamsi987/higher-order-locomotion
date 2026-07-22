"""Sparse incidence matrices and Hodge Laplacians."""

from __future__ import annotations

from dataclasses import dataclass

import scipy.sparse as sp

from topocycle.models.complex import CellComplex


@dataclass(frozen=True)
class HodgeOperators:
    """Sparse boundary operators and associated Hodge Laplacians."""

    b1: sp.csr_matrix
    b2: sp.csr_matrix
    l0: sp.csr_matrix
    l1: sp.csr_matrix
    l2: sp.csr_matrix


def node_edge_incidence(complex_: CellComplex) -> sp.csr_matrix:
    """Construct ``B1`` with -1 at edge sources and +1 at targets."""
    node_index = {node_id: index for index, node_id in enumerate(complex_.node_ids)}
    rows: list[int] = []
    columns: list[int] = []
    data: list[float] = []
    for edge_index, edge in enumerate(complex_.edges):
        rows.extend((node_index[str(edge.source)], node_index[str(edge.target)]))
        columns.extend((edge_index, edge_index))
        data.extend((-1.0, 1.0))
    return sp.csr_matrix((data, (rows, columns)), shape=(len(complex_.nodes), len(complex_.edges)))


def edge_face_incidence(complex_: CellComplex) -> sp.csr_matrix:
    """Construct ``B2`` by comparing face traversal with stored edge orientation."""
    oriented = complex_.edge_index
    rows: list[int] = []
    columns: list[int] = []
    data: list[float] = []
    for face_index, face in enumerate(complex_.faces):
        for source, target in face.boundary:
            if (source, target) in oriented:
                edge_index, sign = oriented[(source, target)], 1.0
            else:
                edge_index, sign = oriented[(target, source)], -1.0
            rows.append(edge_index)
            columns.append(face_index)
            data.append(sign)
    return sp.csr_matrix((data, (rows, columns)), shape=(len(complex_.edges), len(complex_.faces)))


def hodge_laplacians(complex_: CellComplex) -> HodgeOperators:
    """Construct ``B1``, ``B2`` and ``L0``, ``L1``, ``L2``."""
    b1 = node_edge_incidence(complex_)
    b2 = edge_face_incidence(complex_)
    l0 = (b1 @ b1.T).tocsr()
    l1 = (b1.T @ b1 + b2 @ b2.T).tocsr()
    l2 = (b2.T @ b2).tocsr()
    return HodgeOperators(b1, b2, l0, l1, l2)
