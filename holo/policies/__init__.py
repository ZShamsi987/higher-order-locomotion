"""Policy heads and hand-designed baselines.

Imports here are kept narrow: the heavier policy modules pull in torch and
simulator state, so they are imported at the call site instead of whenever the
package is loaded.
"""

from holo.policies.cpg_baseline import CPGLocomotionBaseline, build_cpg_baseline
from holo.policies.joint_type_policy import SharedJointTypePolicy

__all__ = [
    "CPGLocomotionBaseline",
    "SharedJointTypePolicy",
    "build_cpg_baseline",
]
