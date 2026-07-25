# Dynamic topology

A `ComplexSnapshot` combines a timestamp, active complex, edge observation mask, domain metadata, sparse operators, first Betti number, and harmonic basis. `DynamicComplexSequence` owns an instance-local `OperatorCache`; repeated topology keys reuse one validated operator bundle.

The sequence distinguishes:

1. unchanged topology;
2. changed observations on unchanged cells;
3. changed active nodes or edges;
4. added or removed faces;
5. preserved Betti number with a changed basis;
6. harmonic births;
7. harmonic deaths;
8. zero-dimensional harmonic spaces.

Every adjacent pair produces a `TopologyTransition`. Equal-dimensional bases are aligned. A Betti change creates unmatched-component metadata and does not coerce coordinates to a shared dimension.

Signals can vary with active edge sets. Use `AdapterOutput.signal_batch()` to embed them in a first-seen union edge order; absent edges become explicit `NaN` values. A descriptor then applies its configured missing-data policy. The topology layer itself never imputes.

```python
sequence = DynamicComplexSequence(snapshots)
descriptor = AdaptiveHarmonicDescriptor(missing_policy="masked_least_squares")
coordinates = descriptor.fit_transform(sequence, edge_signals)
```

`last_value` state is kept per topology mode. Linear interpolation requires a batch and does not extrapolate beyond the first or last observed value.

