# Quadruped scenario configs

Benchmark configurations that exercise the quadruped adapter through the public
`topocycle` API and CLI. Run them from the `topocyclebench/` directory:

```bash
for config in examples/quadruped_scenarios/*.yaml; do
  topocycle benchmark run "$config"
done
```

They cover clean and noisy comparisons, missing feet, intermittent stance,
contact transitions, Betti-number and basis changes, cross-robot semantic reuse,
disabled-leg re-basing, and filled versus unfilled cycles. Each result directory
includes table-ready aggregate metrics.
