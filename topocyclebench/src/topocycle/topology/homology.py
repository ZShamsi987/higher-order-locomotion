"""First homology and harmonic-basis computations."""

from __future__ import annotations

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg

from topocycle.models.complex import CellComplex
from topocycle.models.results import HarmonicBasis
from topocycle.topology.incidence import HodgeOperators, hodge_laplacians


def numerical_rank(
    matrix: sp.spmatrix | np.ndarray,
    tolerance: float = 1e-10,
    *,
    dense_threshold: int = 512,
) -> int:
    """Compute rank by dense SVD or a sparse Gram-matrix eigensolve.

    The sparse branch grows the number of requested smallest eigenvalues until
    the Gram-matrix nullity is resolved; it avoids densifying large operators.
    """
    if isinstance(matrix, sp.spmatrix) and max(matrix.shape, default=0) > dense_threshold:
        rows, columns = matrix.shape
        dimension = min(rows, columns)
        if dimension == 0 or matrix.nnz == 0:
            return 0
        gram = (matrix.T @ matrix if columns <= rows else matrix @ matrix.T).asfptype().tocsr()
        if dimension == 1:
            return int(bool(gram[0, 0] > tolerance**2))
        largest = float(
            np.abs(scipy.sparse.linalg.eigsh(gram, k=1, which="LM", return_eigenvectors=False)[0])
        )
        if largest == 0.0:
            return 0
        eigenvalue_tolerance = (tolerance * max(matrix.shape) * np.sqrt(largest)) ** 2
        requested = min(dimension - 1, 8)
        while True:
            smallest = scipy.sparse.linalg.eigsh(
                gram,
                k=requested,
                which="SM",
                return_eigenvectors=False,
            )
            nullity = int(np.count_nonzero(np.abs(smallest) <= eigenvalue_tolerance))
            if nullity < requested:
                return dimension - nullity
            if requested == dimension - 1:
                return 1 if largest > eigenvalue_tolerance else 0
            requested = min(dimension - 1, requested * 2)

    values = matrix.toarray() if isinstance(matrix, sp.spmatrix) else np.asarray(matrix)
    if values.size == 0:
        return 0
    singular = scipy.linalg.svdvals(values)
    if singular.size == 0:
        return 0
    threshold = tolerance * max(values.shape) * singular[0]
    return int(np.count_nonzero(singular > threshold))


def first_betti_number(
    complex_: CellComplex,
    tolerance: float = 1e-10,
    operators: HodgeOperators | None = None,
) -> int:
    """Return ``dim ker(B1) - rank(B2)``."""
    ops = operators or hodge_laplacians(complex_)
    return (
        len(complex_.edges) - numerical_rank(ops.b1, tolerance) - numerical_rank(ops.b2, tolerance)
    )


def harmonic_basis(
    complex_: CellComplex,
    tolerance: float = 1e-10,
    operators: HodgeOperators | None = None,
    dense_threshold: int = 512,
) -> HarmonicBasis:
    """Compute an orthonormal basis of ``ker(B1) ∩ ker(B2.T)``.

    Dense SVD is used for small and medium complexes. For larger edge spaces,
    the smallest eigenpairs of the sparse one-Hodge Laplacian are used.
    """
    ops = operators or hodge_laplacians(complex_)
    edge_count = len(complex_.edges)
    expected_dimension = first_betti_number(complex_, tolerance, ops)
    if edge_count == 0 or expected_dimension == 0:
        return HarmonicBasis(
            np.empty((edge_count, 0)),
            complex_.edge_ids,
            np.empty(0),
            tolerance,
            "empty",
            complex_.topology_key,
        )

    if edge_count <= dense_threshold:
        constraints = sp.vstack((ops.b1, ops.b2.T), format="csr").toarray()
        vectors = scipy.linalg.null_space(constraints, rcond=tolerance)
        if vectors.shape[1] != expected_dimension:
            eigenvalues, eigenvectors = scipy.linalg.eigh(ops.l1.toarray())
            indices = np.flatnonzero(np.abs(eigenvalues) <= tolerance)[:expected_dimension]
            vectors = eigenvectors[:, indices]
            selected = eigenvalues[indices]
        else:
            selected = np.zeros(vectors.shape[1])
        method = "dense_null_space"
    else:
        k = min(edge_count - 1, max(expected_dimension + 8, 16))
        eigenvalues, eigenvectors = scipy.sparse.linalg.eigsh(ops.l1, k=k, which="SM")
        order = np.argsort(eigenvalues)
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
        indices = np.flatnonzero(np.abs(eigenvalues) <= tolerance)[:expected_dimension]
        if len(indices) != expected_dimension:
            raise RuntimeError(
                "Sparse harmonic solve did not recover the expected nullity; "
                "increase dense_threshold or relax tolerance"
            )
        vectors, selected = eigenvectors[:, indices], eigenvalues[indices]
        vectors, _ = np.linalg.qr(vectors)
        method = "sparse_eigsh"
    return HarmonicBasis(
        vectors[:, :expected_dimension],
        complex_.edge_ids,
        selected[:expected_dimension],
        tolerance,
        method,
        complex_.topology_key,
        {"betti_1": expected_dimension},
    )
