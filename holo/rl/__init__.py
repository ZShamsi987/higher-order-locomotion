"""Training loops.

Exposes the single-agent and multi-agent PPO implementations and their
configuration dataclasses. Importing the package does not initialise torch
devices or simulator state; that happens when a trainer is constructed.
"""

from holo.rl.mappo import MAPPO, MAPPOConfig
from holo.rl.ppo import GaussianActorCritic, PPO, PPOConfig

__all__ = [
    "GaussianActorCritic",
    "MAPPO",
    "MAPPOConfig",
    "PPO",
    "PPOConfig",
]
