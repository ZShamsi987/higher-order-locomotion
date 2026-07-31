"""Dependency-light protocol constants shared by PyTorch and JAX RHMP."""

RHMP_METRIC_CONTRACT = "rhmp-spd-cell-metric-v1"
RHMP_COCHAIN_FRAME_CONTRACT = "orthogonal-channel-frame-equivariant-v1"
RHMP_EPSILON = 1e-6

__all__ = [
    "RHMP_COCHAIN_FRAME_CONTRACT",
    "RHMP_EPSILON",
    "RHMP_METRIC_CONTRACT",
]
