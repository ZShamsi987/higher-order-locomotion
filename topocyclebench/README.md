# TopoCycleBench

<p align="center">
  <img src="../docs/media/topocycle_gait.gif" width="760" alt="A trot-to-pace gait with a lost leg, read as a changing cell complex">
</p>

TopoCycleBench is an open-source Python toolkit for representing, measuring, benchmarking, and visualizing cyclic coordination signals on systems whose topology or observations change over time. Its core works with oriented nodes, edges, faces, edge signals, masks, and dynamic topology snapshots. Built-in adapters cover coupled oscillators and quadruped gait data.

The library deliberately does **not** claim that harmonic coordinates always beat least squares. On a clean, fixed, fully observed complex, an orthonormal harmonic projection and a suitable least-squares cycle estimator can be equivalent. Topology becomes especially relevant when active edges or filled faces change, cycles appear or disappear, or bases must be aligned between systems.

## Install

TopoCycleBench requires Python 3.11 or later.

```bash
cd topocyclebench
python3 -m pip install -e .
```

For tests and development tools:

```bash
python3 -m pip install -e '.[dev]'
pytest
```

## Python API

```python
from topocycle import CellComplex, EdgeSignal
from topocycle.decomposition import hodge_decompose
from topocycle.descriptors import AdaptiveHarmonicDescriptor

complex_ = CellComplex(
    nodes=["a", "b", "c", "d"],
    edges=[("a", "b"), ("b", "c"), ("c", "d"), ("d", "a"), ("a", "c")],
    faces=[["a", "b", "c"]],
)
signal = EdgeSignal.from_mapping(
    {
        ("a", "b"): 0.8,
        ("b", "c"): 0.7,
        ("c", "d"): 0.9,
        ("d", "a"): 0.8,
        ("a", "c"): 0.1,
    }
)

result = hodge_decompose(complex_, signal)
print(result.energy)
print(result.reconstruction_error)

coordinate = AdaptiveHarmonicDescriptor().fit_transform(complex_, signal)
print(coordinate.values)
```

The examples are executable from the repository root:

```bash
python3 examples/basic_hodge_decomposition.py
python3 examples/dynamic_topology.py
python3 examples/oscillator_benchmark.py
python3 examples/quadruped_gait_benchmark.py
python3 examples/gait_topology_animation.py --output gait_topology.gif
```

The last example produces the animation at the top of this page: a trot blends
into a pace, the rear-right foot is then removed, and every frame is decomposed
into gradient, curl, and harmonic parts while the first Betti number follows the
contact pattern.

## CLI

```bash
topocycle --help
topocycle validate tests/fixtures/one_cycle.yaml
topocycle inspect tests/fixtures/filled_triangle.yaml
topocycle decompose tests/fixtures/one_cycle.yaml tests/fixtures/circulation_signal.json
```

Generate data:

```bash
topocycle generate oscillator --steps 200 --state traveling_wave --output data/wave
topocycle generate quadruped --gait trot --steps 2000 --noise 0.1 --output data/trot_noise
```

Run, compare, visualize, and report experiments:

```bash
topocycle benchmark run configs/quadruped_contact_transition.yaml
topocycle benchmark compare results/run-a results/run-b --output reports/comparison
topocycle visualize results/run-a
topocycle report results/run-a
```

Every benchmark output contains a manifest, environment record, Parquet raw results, CSV/JSON summaries, external NumPy arrays, PNG/PDF figures, CSV/LaTeX tables, and Markdown/self-contained HTML reports. Undefined outputs remain in the raw data and are counted explicitly.

A small, complete output is checked in at `examples/generated_report/` for format inspection. Ready-made quadruped scenarios live in `examples/quadruped_scenarios/`.

## Package map

- `topocycle.models`: typed cells, complexes, signals, results, and dynamic snapshots.
- `topocycle.topology`: sparse incidence matrices, validation, homology, caching, and alignment.
- `topocycle.decomposition`: stable gradient/curl/harmonic decomposition.
- `topocycle.descriptors`: adaptive harmonic, fixed least-squares, direct-difference, and learned-model extension interfaces.
- `topocycle.adapters`: oscillator and quadruped domain adapters.
- `topocycle.benchmark`: deterministic scenarios, metrics, sweeps, aggregation, and persistence.
- `topocycle.visualization` and `topocycle.reporting`: reusable static plots and experiment reports.

See `docs/` for mathematical conventions, dynamic topology behavior, extension guides, and the benchmark protocol. The architecture decision is recorded in `docs/adr/0001-domain-neutral-core.md`.

## License and citation

TopoCycleBench is distributed under the BSD 3-Clause License. Cite the software using `CITATION.cff`.
