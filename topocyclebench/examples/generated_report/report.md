# TopoCycleBench report: example-generated-report

## Experiment contract

- Topology modes observed: 1.
- Topology keys: 5d458c5acc9ef2e4468446cd8053c04154d0b29e0a16305480a244569df7ff4e.
- Topology changed during the experiment: no.
- Missing-data policies: error.
- Basis alignment: Consecutive equal-dimensional bases used sign/orthogonal Procrustes alignment; dimension changes were reported as undefined comparisons.
- Estimated undefined descriptor samples: 0; these remain visible in raw and aggregate results.
- Clean-case comparison: Adaptive harmonic and fixed least squares tied under the configured tolerance (0 versus 0).

## Summary

| scenario | descriptor | parameter_nodes | parameter_cycles | parameter_steps | runs | coordinate_mse_mean | descriptor_availability_mean | undefined_output_rate_mean | coordinate_discontinuity_mean | runtime_per_sample_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean_fixed_topology | AdaptiveHarmonicDescriptor | 4 | 1 | 8 | 1 | 0 | 1 | 0 |  | 2.9875e-05 |
| clean_fixed_topology | FixedLeastSquaresCycleDescriptor | 4 | 1 | 8 | 1 | 0 | 1 | 0 |  | 3.2531e-05 |

## Figures

### Coordinate Error

![coordinate-error](figures/coordinate-error.png)

### Descriptor Availability

![descriptor-availability](figures/descriptor-availability.png)

### Runtime Scaling

![runtime-scaling](figures/runtime-scaling.png)

## Reproducibility

See `manifest.yaml` for configuration, descriptors, seeds, dataset hash, dependency versions, timestamp, and Git commit. Large coordinate arrays are stored in `arrays/`; they are not embedded in JSON.

Undefined runs are not removed from `raw_results.parquet`. Aggregate columns include finite and undefined counts.