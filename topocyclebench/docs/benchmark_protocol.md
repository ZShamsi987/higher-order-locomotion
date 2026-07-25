# Benchmark protocol

A benchmark YAML names a scenario, adapter, seed, trial count, base parameters, sweep values, and descriptor configurations. Seeds are derived deterministically from the base seed, parameter index, and trial.

Built-in scenarios are clean fixed topology, additive noise, missing edges, dynamic face filling, abrupt topology transitions, cross-system reuse, and topology-changing transfer.

```yaml
scenario: missing_edges
adapter: oscillator
seed: 42
trials: 5
parameters: {nodes: 6, cycles: 2, steps: 300}
sweep: {missing_fraction: [0.0, 0.1, 0.3]}
descriptors:
  - {name: adaptive_harmonic, missing_policy: masked_least_squares}
  - {name: fixed_least_squares, missing_policy: masked_least_squares}
```

The runner records raw failures, availability, comparable sample counts, dimension mismatches, coordinate and projection errors, classification diagnostics, transition/recovery measures, alignment, runtime, construction time, memory, boundary residual, and Hodge reconstruction residual.

Aggregation computes mean, sample standard deviation, median, 95% confidence interval, finite count, and undefined count. Failed or undefined runs remain in the raw Parquet file and do not disappear from aggregate accounting.

The report contract states topology modes and changes, missing policy, basis alignment, undefined outputs, and whether clean harmonic/least-squares errors tied within tolerance.

