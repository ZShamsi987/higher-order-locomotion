"""Harmonic-basis alignment with explicit dimension-change reporting."""

from __future__ import annotations

import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment

from topocycle.models.results import BasisAlignmentResult, HarmonicBasis


def _as_matrix(value: HarmonicBasis | np.ndarray) -> np.ndarray:
    return value.vectors if isinstance(value, HarmonicBasis) else np.asarray(value, dtype=float)


def align_harmonic_bases(
    source: HarmonicBasis | np.ndarray,
    target: HarmonicBasis | np.ndarray,
    *,
    tolerance: float = 1e-8,
    semantic_templates: np.ndarray | None = None,
) -> BasisAlignmentResult:
    """Align ``source`` columns to ``target`` using signs, matching, or Procrustes.

    Both matrices must use the same ambient edge order. Dimension changes are
    reported explicitly; the function only aligns the matched subspace and marks
    the full coordinate comparison undefined.
    """
    source_values = _as_matrix(source)
    target_values = _as_matrix(target)
    if source_values.ndim != 2 or target_values.ndim != 2:
        raise ValueError("Bases must be two-dimensional matrices")
    if source_values.shape[0] != target_values.shape[0]:
        raise ValueError("Bases require a shared ambient edge space before alignment")
    source_dim, target_dim = source_values.shape[1], target_values.shape[1]

    if semantic_templates is not None:
        templates = np.asarray(semantic_templates, dtype=float)
        if templates.shape[0] != source_values.shape[0]:
            raise ValueError("Semantic templates and bases need the same edge rows")
        target_values = templates
        target_dim = templates.shape[1]

    if source_dim == 0 and target_dim == 0:
        return BasisAlignmentResult(
            0,
            0,
            source_values.copy(),
            np.empty((0, 0)),
            [],
            [],
            [],
            1.0,
            "exact",
            "empty",
            "Both harmonic spaces are zero-dimensional.",
        )
    if source_dim == 0 or target_dim == 0:
        return BasisAlignmentResult(
            source_dim,
            target_dim,
            source_values.copy(),
            np.zeros((source_dim, target_dim)),
            [],
            list(range(source_dim)),
            list(range(target_dim)),
            None,
            "undefined",
            "dimension_change",
            "One topology has no harmonic component; coordinates are not comparable.",
        )

    correlation = source_values.T @ target_values
    source_indices, target_indices = linear_sum_assignment(-np.abs(correlation))
    matches = list(zip(source_indices.tolist(), target_indices.tolist(), strict=True))
    matched_scores = [abs(float(correlation[i, j])) for i, j in matches]
    score = float(np.mean(matched_scores)) if matched_scores else None
    unmatched_source = sorted(set(range(source_dim)) - set(source_indices.tolist()))
    unmatched_target = sorted(set(range(target_dim)) - set(target_indices.tolist()))

    if source_dim != target_dim:
        transform = np.zeros((source_dim, target_dim))
        for source_index, target_index in matches:
            sign = 1.0 if correlation[source_index, target_index] >= 0 else -1.0
            transform[source_index, target_index] = sign
        aligned = source_values @ transform
        return BasisAlignmentResult(
            source_dim,
            target_dim,
            aligned,
            transform,
            matches,
            unmatched_source,
            unmatched_target,
            score,
            "undefined",
            "partial_match",
            "The first Betti number changed; matched components are reported but full "
            "coordinate comparison is undefined.",
        )

    if source_dim == 1:
        sign = 1.0 if correlation[0, 0] >= 0 else -1.0
        transform = np.array([[sign]])
        aligned = source_values @ transform
        method = "sign"
    else:
        transform, _ = scipy.linalg.orthogonal_procrustes(source_values, target_values)
        aligned = source_values @ transform
        method = "orthogonal_procrustes"
    relative_error = float(
        np.linalg.norm(aligned - target_values)
        / max(float(np.linalg.norm(target_values)), tolerance)
    )
    status = "exact" if relative_error <= tolerance else "approximate"
    return BasisAlignmentResult(
        source_dim,
        target_dim,
        aligned,
        transform,
        matches,
        unmatched_source,
        unmatched_target,
        score,
        status,
        method,
        f"Equal-dimensional bases aligned with relative error {relative_error:.3e}.",
        {"relative_error": relative_error},
    )


def embed_basis_on_edges(
    basis: HarmonicBasis,
    edge_ids: tuple[str, ...],
) -> np.ndarray:
    """Embed basis rows into a supplied union edge order, filling absent rows with zero."""
    target_index = {edge_id: index for index, edge_id in enumerate(edge_ids)}
    result = np.zeros((len(edge_ids), basis.dimension))
    for source_index, edge_id in enumerate(basis.edge_ids):
        if edge_id in target_index:
            result[target_index[edge_id]] = basis.vectors[source_index]
    return result


def align_bases_on_union(
    source: HarmonicBasis,
    target: HarmonicBasis,
    *,
    tolerance: float = 1e-8,
) -> BasisAlignmentResult:
    """Align bases with different active edge sets after union-space embedding."""
    edge_ids = tuple(dict.fromkeys((*source.edge_ids, *target.edge_ids)))
    source_embedded = embed_basis_on_edges(source, edge_ids)
    target_embedded = embed_basis_on_edges(target, edge_ids)
    result = align_harmonic_bases(source_embedded, target_embedded, tolerance=tolerance)
    result.metadata["union_edge_ids"] = list(edge_ids)
    return result
