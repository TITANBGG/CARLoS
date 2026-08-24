"""
train_sac_speed_obs.py — SAC + speed-augmented observation, fresh approach.

Five PPO experiments (baseline curriculum, Stage3_Hard, Stage4 speed-zone
retraining, ExpA learning-rate/entropy sweep, ExpB staged retraining) all
plateaued at a hard ceiling of ~20 mph. The working hypothesis: the agent is
"speed-blind". CarlosGymEnv's observation is 12 raw sensor distances only
(rlagent/carlos_gym_env.py) — there is no signal telling the policy how fast
the vehicle is currently going, so it cannot learn a speed-conditioned
braking/steering policy. PPO's fixed (or manually-annealed) entropy bonus
also gave it little reason to keep exploring once it found a locally-safe
low-speed strategy.

This script attacks both suspected causes at once:
  1. Observation: extend 12 sensor distances -> 13D by appending the
     vehicle's current speed (vehicle.speed_mph, normalised to [0, 1] by
     dividing by 75 mph, the top of the training speed range).
  2. Algorithm: switch from PPO to SAC. SAC maximises a reward-plus-entropy
     objective with automatically tuned entropy (ent_coef="auto"), so it
     keeps exploring the high-speed region for as long as doing so is
     underexplored, rather than relying on a hand-set entropy coefficient
     that barely moved the ceiling across five PPO attempts.
  3. Curriculum: bias 60% of episodes to start in the [18, 30] mph zone
     that surrounds the discovered ceiling (same zone Stage4 oversampled
     for PPO, see train_stage4.py), with the remaining 40% drawn from the
     full [10, 75] mph range so the policy doesn't overfit to the zone.

IMPORTANT — sembas_evaluator.py compatibility
-----------------------------------------------
sembas_evaluator.py's ScenarioEvaluator builds a plain CarlosGymEnv (12D
observation) and calls model.predict(obs, ...). A SAC model trained on the
13D SpeedAwareEnv observation space will NOT accept a 12D observation from
that evaluator as-is (shape mismatch). Before running SEMBAS scans against
a checkpoint produced by this script, sembas_evaluator.py needs to wrap its
env in SpeedAwareEnv (imported from this module) so evaluate() builds and
steps a 13D env matching what the model was trained on.

Run
---
export SDL_VIDEODRIVER=dummy PYTHONPATH=/mnt/c/Users/lucca/Documents/CARLoS-Agents && source ~/rl_venv313/bin/activate && python rlagent/train_sac_speed_obs.py 2>&1 | tee /tmp/sac_training.log
"""

import os
import random

import numpy as np
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback

from rlagent.carlos_gym_env import CarlosGymEnv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# CURRICULUM POOL
# =============================================================================
# Fresh SAC run (not continuing from a PPO checkpoint), so the geometry pool
# covers the full Stage3_Hard difficulty range from the start rather than
# ramping through easy stages first — SAC's replay buffer and auto-entropy
# exploration are expected to handle the harder pool directly.
LANE_POOL = [14, 12, 11, 10]
OBS_POOL = [4, 6, 8, 10]

REWARD_POOL = [
    {'in_lane':  1.0, 'in_motion':  0.5, 'collision': -10.0, 'out_lane':  -5.0},
    {'in_lane':  1.0, 'in_motion':  1.0, 'collision':  -5.0, 'out_lane':  -2.0},
    {'in_lane':  2.0, 'in_motion':  0.3, 'collision': -50.0, 'out_lane': -20.0},
]

# Speed-zone bias: 60% of episodes start in the [18, 30] mph zone where prior
# PPO runs plateaued, 40% draw uniformly from the full training range.
SPEED_OVERSAMPLE_FRAC = 0.6
SPEED_OVERSAMPLE_RANGE = (18.0, 30.0)
FULL_SPEED_RANGE = (10.0, 75.0)

MAX_SPEED_MPH = 75.0  # normalisation ceiling for the appended speed observation

TOTAL_TIMESTEPS = 500_000
CHECKPOINT_SAVE_FREQ = 50_000


# =============================================================================
# OBSERVATION WRAPPER — adds normalised vehicle speed to the 12D sensor obs
# =============================================================================

class SpeedAwareEnv(gym.ObservationWrapper):
    """Extends the 12D sensor observation with normalized vehicle speed."""

    def __init__(self, env):
        super().__init__(env)
        # Extend observation space from 12D to 13D
        orig = env.observation_space
        low = np.append(orig.low, 0.0)
        high = np.append(orig.high, 1.0)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, obs):
        speed_norm = min(self.env.unwrapped.vehicle.speed_mph / MAX_SPEED_MPH, 1.0)
        return np.append(obs, speed_norm).astype(np.float32)


# =============================================================================
# BIASED CURRICULUM — 60/40 speed-zone oversampling, layered on SpeedAwareEnv
# =============================================================================

class SpeedBiasedEnv(SpeedAwareEnv):
    """
    SpeedAwareEnv plus the Stage4-style biased speed curriculum
    (train_stage4.py's Stage4SpeedExtEnv): lane width, obstacle count, and
    reward weights are re-randomised every episode from LANE_POOL / OBS_POOL /
    REWARD_POOL, and the initial speed is drawn from a mixture — 60% from the
    [18, 30] mph ceiling zone, 40% uniformly from the full [10, 75] mph range.

    Composition order: base CarlosGymEnv -> SpeedAwareEnv (13D observation)
    -> SpeedBiasedEnv (biased reset() layered on top).
    """

    def __init__(self, lane_pool=LANE_POOL, obs_pool=OBS_POOL, reward_pool=REWARD_POOL,
                 speed_oversample_frac=SPEED_OVERSAMPLE_FRAC,
                 speed_oversample_range=SPEED_OVERSAMPLE_RANGE,
                 full_speed_range=FULL_SPEED_RANGE):
        self._lane_pool = lane_pool
        self._obs_pool = obs_pool
        self._reward_pool = reward_pool
        self._speed_oversample_frac = speed_oversample_frac
        self._speed_oversample_range = speed_oversample_range
        self._full_speed_range = full_speed_range

        base_env = CarlosGymEnv(
            lane_width_ft=random.choice(lane_pool),
            num_obstacles=random.choice(obs_pool),
            reward_weights=random.choice(reward_pool),
        )
        super().__init__(base_env)

    def _sample_speed_range(self):
        if random.random() < self._speed_oversample_frac:
            return list(self._speed_oversample_range)
        return list(self._full_speed_range)

    def reset(self, seed=None, options=None):
        lw = random.choice(self._lane_pool)
        no = random.choice(self._obs_pool)
        rw = random.choice(self._reward_pool)

        # Reinitialise the wrapped base env in place: rebuilds lane, obstacles,
        # sim cleanly. Mirrors Stage4SpeedExtEnv.reset() in train_stage4.py,
        # adapted for a Wrapper (self.env holds the base env) instead of a
        # CarlosGymEnv subclass (where the base class reinitialises self).
        CarlosGymEnv.__init__(self.env, lane_width_ft=lw, num_obstacles=no, reward_weights=rw)

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.env.current_step = 0

        self.env.sim.sim_random_reset(speed_range=self._sample_speed_range())
        obs = self.env._get_observation()
        return self.observation(obs), {}


# =============================================================================
# TRAINING
# =============================================================================

def main():
    print("=== SAC + Speed Observation Training ===")
    print(
        "Observation: 13D (12 sensors + normalized speed). "
        "Algorithm: SAC with auto entropy. "
        "Curriculum: 60% high-speed scenarios."
    )
    print(f"  Total timesteps  : {TOTAL_TIMESTEPS:,}")
    print(f"  Speed mix        : {SPEED_OVERSAMPLE_FRAC * 100:.0f}% in "
          f"{SPEED_OVERSAMPLE_RANGE} mph, "
          f"{(1 - SPEED_OVERSAMPLE_FRAC) * 100:.0f}% uniform in {FULL_SPEED_RANGE} mph")
    print(f"  Geometry pool    : lane_widths={LANE_POOL}, obs_counts={OBS_POOL}")
    print("=" * 68)

    env = SpeedBiasedEnv()

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=500_000,
        learning_starts=5_000,   # collect 5k steps before training starts
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",          # SAC's automatic entropy tuning — this is key
        target_update_interval=1,
        verbose=1,
        tensorboard_log=None,
        device="auto",
    )

    checkpoint_dir = os.path.join(ROOT_DIR, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_cb = CheckpointCallback(
        save_freq=CHECKPOINT_SAVE_FREQ,
        save_path=checkpoint_dir,
        name_prefix="sac_speed_obs",
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=checkpoint_cb,
    )

    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    # "ppo_" prefix kept for compatibility with sembas_client's checkpoint naming
    # convention, even though this checkpoint is a SAC model.
    out_path = os.path.join(models_dir, "ppo_carlos_sac_speed_obs_500k")
    model.save(out_path)

    env.close()

    print("=" * 68)
    print(f"  Training complete. Total steps: {TOTAL_TIMESTEPS:,}")
    print(f"  Saved: {out_path}.zip")
    print("=" * 68)


if __name__ == "__main__":
    main()


# Run: export SDL_VIDEODRIVER=dummy PYTHONPATH=/mnt/c/Users/lucca/Documents/CARLoS-Agents && source ~/rl_venv313/bin/activate && python rlagent/train_sac_speed_obs.py 2>&1 | tee /tmp/sac_training.log
