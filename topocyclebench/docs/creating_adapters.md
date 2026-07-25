# Creating adapters

Subclass `topocycle.adapters.DomainAdapter` and implement `generate(**configuration)` plus `metadata()`. Return an `AdapterOutput` containing one `ComplexSnapshot` and one `EdgeSignal` per sample.

```python
class MyAdapter(DomainAdapter):
    def generate(self, **configuration):
        snapshots = [...]  # domain events translated to core cells and masks
        signals = [...]    # oriented edge signals in each active complex
        return AdapterOutput(DynamicComplexSequence(snapshots), signals)

    def metadata(self):
        return {"name": type(self).__name__}
```

Keep domain terms in the adapter. The core should receive only normalized cell IDs, explicit orientation, edge values, observation masks, and free-form metadata.

Semantic generators are edge-by-coordinate templates in the same edge order as a harmonic basis. Pass a template or topology-keyed template mapping to `AdaptiveHarmonicDescriptor(semantic_templates=...)`. A dimension mismatch remains undefined.

To add a descriptor, subclass `CycleDescriptor`. To add a learned embedding, subclass `LearnedCycleDescriptor`; training a neural model is intentionally outside version 1. To add a scenario, build an `AdapterOutput`, then reuse benchmark metrics and aggregation. To add a plot, accept model/result objects and return a Matplotlib figure. Do not create figures inside scenario generation.

