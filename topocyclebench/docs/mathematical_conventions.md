# Mathematical conventions

## Orientation

An `OrientedEdge(source, target)` is stored in exactly that direction. `B1` has `-1` at the source row and `+1` at the target row. A signal supplied on the reverse endpoint pair is negated when converted to the stored edge order.

An `OrientedFace` stores a cyclic node sequence. Its `B2` column is `+1` when boundary traversal agrees with an edge and `-1` when it opposes the edge. Reversing an entire face orientation negates its `B2` column without changing its image.

These conventions make the boundary identity `B1 @ B2 = 0` explicit and testable. Missing boundary edges are structural errors, not numerical zeros.

## Operators

- `L0 = B1 @ B1.T`
- `L1 = B1.T @ B1 + B2 @ B2.T`
- `L2 = B2.T @ B2`

The first Betti number is `edge_count - rank(B1) - rank(B2)`. The harmonic basis is the null space of vertically stacked constraints `[B1; B2.T]`. Small systems use dense SVD; large edge spaces use the smallest eigenpairs of sparse `L1`.

## Hodge decomposition

Gradient and curl projections use SVD least squares. Harmonic projection uses an orthonormal null-space basis. Every result stores relative reconstruction and orthogonality errors, tolerance, energy, edge order, topology key, and Betti number.

Numerical rank depends on tolerance. Results created with different tolerances should not be mixed without recording that difference.

## Basis non-uniqueness

For one dimension, alignment corrects sign. For multiple dimensions, component matching is reported and an orthogonal Procrustes transform aligns equal-dimensional subspaces. When dimensions differ, a partial match may be shown but the overall comparison is explicitly `undefined`.

