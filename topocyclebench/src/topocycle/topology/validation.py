"""Validation helpers for oriented complexes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from topocycle.exceptions import ComplexValidationError
from topocycle.models.complex import CellComplex
from topocycle.topology.incidence import HodgeOperators, hodge_laplacians


@dataclass(frozen=True)
class ValidationReport:
    """Numerical and structural complex-validation result."""

    valid: bool
    boundary_residual: float
    tolerance: float
    nodes: int
    edges: int
    faces: int
    message: str

    def to_dict(self) -> dict[str, float | int | bool | str]:
        """Return a JSON-compatible report."""
        return self.__dict__.copy()


def boundary_residual(operators: HodgeOperators) -> float:
    """Return the maximum absolute entry of ``B1 @ B2``."""
    boundary = operators.b1 @ operators.b2
    if boundary.nnz == 0:
        return 0.0
    return float(np.max(np.abs(boundary.data)))


def validate_complex(complex_: CellComplex, tolerance: float = 1e-12) -> ValidationReport:
    """Validate cells and the boundary-of-a-boundary identity.

    Raises:
        ComplexValidationError: if ``B1 @ B2`` is nonzero beyond ``tolerance``.
    """
    complex_.validate_cells()
    operators = hodge_laplacians(complex_)
    residual = boundary_residual(operators)
    if residual > tolerance:
        raise ComplexValidationError(
            "Invalid oriented face boundary: B1 @ B2 is not zero "
            f"(max residual {residual:.3e}, tolerance {tolerance:.3e}). "
            "Check face node order and edge orientations."
        )
    return ValidationReport(
        True,
        residual,
        tolerance,
        len(complex_.nodes),
        len(complex_.edges),
        len(complex_.faces),
        "The complex satisfies B1 @ B2 = 0 within tolerance.",
    )
