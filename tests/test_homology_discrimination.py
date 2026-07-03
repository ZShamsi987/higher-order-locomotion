"""The gait direction metric is insensitive to contact-adaptive readout scaling."""

import numpy as np

from holo.eval.gait_readout import (
    ContactAdaptiveGaitReader,
    LeastSquaresGaitReader,
    coherence_edge_signal,
)
from holo.morphology.gait_homology import (
    LEG_PHASE_PATTERNS,
    PURE_GAIT_NAMES,
    observed_edge_mask,
)


def test_direction_metric_ignores_the_silent_edge_scale_difference() -> None:
    """Pure-gait labels tie even though the readers return different magnitudes."""
    silent_feet = ("FL",)
    mask = observed_edge_mask(silent_feet)
    adaptive = ContactAdaptiveGaitReader()
    fixed = LeastSquaresGaitReader()

    for gait in PURE_GAIT_NAMES:
        signal = coherence_edge_signal(LEG_PHASE_PATTERNS[gait])
        masked_signal = np.where(mask, signal, 0.0)
        adaptive_readout = adaptive.read(masked_signal, silent_feet=silent_feet)
        fixed_readout = fixed.read(masked_signal, silent_feet=silent_feet)

        assert adaptive_readout.prediction == fixed_readout.prediction == gait
        assert not np.allclose(
            adaptive_readout.coordinates, fixed_readout.coordinates
        )
