# Concepts

TopoCycleBench treats an observed coordination pattern as a real-valued signal on oriented graph edges. Nodes identify components, edges identify directed relationships, and an optional oriented face declares that a local cycle is filled. A filled cycle contributes curl structure but not a global harmonic generator.

For an edge signal `x`, the discrete Hodge decomposition is

`x = x_gradient + x_curl + x_harmonic + residual`.

The three modeled components are mutually orthogonal. Gradient flow lies in the image of `B1.T`, curl flow lies in the image of `B2`, and harmonic flow lies in `ker(B1) ∩ ker(B2.T)`. The harmonic dimension is the first Betti number.

Harmonic coordinates are coefficients in a numerical basis. A basis is not semantic by itself: signs, order, and rotations may change while spanning the same subspace. Use alignment reports or semantic templates before comparing coordinates.

## Interpretation limits

- Harmonic coordinates do not contain extra information in every clean fixed-topology case.
- Redundant measurements can explain ordinary least-squares noise robustness.
- Fixed least squares is a legitimate baseline, not a straw method.
- Active topology matters most when edges or filled faces change.
- A coordinate comparison is undefined when the first Betti numbers differ; TopoCycleBench reports matched and unmatched components without zero padding.
- Wrapped relative phases can contain branch-dependent circulation. Users should record phase conventions and avoid interpreting a coordinate without its topology and basis metadata.

