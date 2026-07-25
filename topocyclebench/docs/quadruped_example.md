# Quadruped gait adapter

`QuadrupedGaitAdapter` maps four foot phases to wrapped oriented relative-phase signals on `K4`. Its default names are front-left, front-right, rear-left, and rear-right, but any four unique names and arbitrary robot metadata are accepted.

Synthetic generators cover trot, pace, bound, walk, and a trot-to-pace transition. Contacts can fill every triangle whose three feet are in stance. Disabling a foot removes its node and incident edges. `mask_contact_edges=True` explicitly marks stance-adjacent phase observations unavailable; `unavailable_feet=["rear-right"]` keeps the topology fixed while marking one foot's incident sensors unavailable.

```python
adapter = QuadrupedGaitAdapter(robot_metadata={"model": "robot-a", "scale": 1.0})
data = adapter.generate(
    gait="trot_to_pace",
    steps=500,
    fill_contact_faces=True,
    mask_contact_edges=False,
    seed=4,
)
```

For a clean fixed comparison, set `fill_contact_faces=False`. For contact-adaptive behavior, enable filled faces. For the disabled-leg transfer case, supply a per-index mapping such as `{250: ["rear-right"], ...}`.

The full comparison configs run adaptive harmonic, fixed full-graph least squares, and direct differences. A clean tie is valid. Under contact and topology changes, compare availability, discontinuity, re-basing reports, and coordinate error only where dimensions match.
