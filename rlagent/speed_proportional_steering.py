"""
speed_proportional_steering.py — Variable-ratio steering wrapper for CARLoS.

ROOT CAUSE: The PPO policy maps sensor observations to steering angles without
any knowledge of vehicle speed. At 40 mph, the same steering command causes
~4x the lateral displacement per step vs 10 mph. The agent applies low-speed
reflexes at high speed and overshoots the lane.

FIX: Scale the steering action by (reference_speed / current_speed) before it
reaches the physics engine. At 40 mph, a 1.0 rad command becomes 0.5 rad. This
is "variable ratio steering" — the same mechanism real vehicles use at highway
speeds to prevent overcorrection.

The existing PPO policy requires NO retraining. The wrapper is applied at
inference time only.

Usage
-----
from rlagent.speed_proportional_steering import SpeedProportionalSteeringEnv

env = CarlosGymEnv(...)
env = SpeedProportionalSteeringEnv(env, reference_speed_mph=15.0)
# Now actions from the policy are automatically scaled.
"""

import numpy as np
import gymnasium as gym


class SpeedProportionalSteeringEnv(gym.ActionWrapper):
    """
    Scales the steering component of each action by (reference_speed / speed).

    At speeds below reference_speed the scale is clamped to 1.0 (no
    amplification). At higher speeds the scale decreases proportionally,
    reducing the effective turning radius per step and preventing overshoot.

    Parameters
    ----------
    env : gym.Env
        Base CarlosGymEnv (or any wrapper on top of it).
    reference_speed_mph : float
        Speed at which no scaling is applied (scale = 1.0).
        All training was done in the ~10-20 mph range; 15 mph is a reasonable
        midpoint of the policy's learned distribution.
    min_scale : float
        Hard floor on the scale factor so steering is never reduced below this
        fraction at extreme speeds.  Default 0.15.
    """

    def __init__(
        self,
        env: gym.Env,
        reference_speed_mph: float = 15.0,
        min_scale: float = 0.15,
    ):
        super().__init__(env)
        self.reference_speed_mph = reference_speed_mph
        self.min_scale = min_scale

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Scale the steering component of action by (ref_speed / current_speed).

        action[0] = steering  (rad, scaled)
        action[1] = acceleration (unchanged)
        """
        current_speed = self.env.unwrapped.vehicle.speed_mph
        if current_speed > 0.1:
            scale = self.reference_speed_mph / current_speed
            # Clamp: never amplify (cap at 1.0), never over-damp (floor at min_scale)
            scale = float(np.clip(scale, self.min_scale, 1.0))
        else:
            scale = 1.0

        return np.array(
            [action[0] * scale, action[1]],
            dtype=np.float32,
        )

    def reverse_action(self, action: np.ndarray) -> np.ndarray:
        """Invert the scaling (for logging / analysis)."""
        current_speed = self.env.unwrapped.vehicle.speed_mph
        if current_speed > 0.1:
            scale = self.reference_speed_mph / current_speed
            scale = float(np.clip(scale, self.min_scale, 1.0))
        else:
            scale = 1.0
        return np.array(
            [action[0] / scale if scale != 0 else action[0], action[1]],
            dtype=np.float32,
        )
