"""
train_stage4.py — Stage 4 boundary-aware retraining.

The Boundary-Aware Retraining Planner identified a hard speed ceiling at
~20.1 mph in the Stage3-282k checkpoint (SEMBAS scan: 40.3% pass rate,
coverage 12.84%, near-boundary fail prob 0.816). This script continues
training from that checkpoint with episodes oversampled in the [18, 30]
mph zone surrounding the discovered ceiling, while keeping the Stage3_Hard
lane-width / obstacle-count distribution unchanged so the fix is targeted
at the speed axis specifically.
"""

import os
import random

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

from rlagent.carlos_gym_env import CarlosGymEnv
from rlagent.ppo_training import REWARD_POOL

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Same geometry pool Stage3_Hard trained on (rlagent/ppo_training.py) — held fixed.
STAGE3_LANE_WIDTHS = [14, 12, 11, 10]
STAGE3_OBS_COUNTS = [4, 6, 8, 10]

SPEED_OVERSAMPLE_FRAC = 0.6
SPEED_OVERSAMPLE_RANGE = (18.0, 30.0)
FULL_SPEED_RANGE = (10.0, 75.0)

BASE_CHECKPOINT_STEPS = 282272
BASE_CHECKPOINT = os.path.join(
    ROOT_DIR, "checkpoints", f"ppo_Stage3_Hard_{BASE_CHECKPOINT_STEPS}_steps"
)
ADDITIONAL_TIMESTEPS = int(os.environ.get("STAGE4_TIMESTEPS", 150_000))
CHECKPOINT_SAVE_FREQ = 10_000


class Stage4SpeedExtEnv(CarlosGymEnv):
    """
    CarlosGymEnv with the Stage3_Hard geometry pool, but with the initial
    episode speed drawn from a mixture: SPEED_OVERSAMPLE_FRAC of episodes
    sample from SPEED_OVERSAMPLE_RANGE (the discovered failure zone),
    the rest sample uniformly from the full FULL_SPEED_RANGE.

    Mirrors CurriculumEnv in ppo_training.py (reinitialise the whole env at
    reset() to get a fresh lane/obstacle layout), but calls
    sim.sim_random_reset(speed_range=...) directly instead of going through
    CarlosGymEnv.reset()'s default [10, 75] range.
    """

    def __init__(self, lane_pool=STAGE3_LANE_WIDTHS, obs_pool=STAGE3_OBS_COUNTS,
                 reward_pool=REWARD_POOL,
                 speed_oversample_frac=SPEED_OVERSAMPLE_FRAC,
                 speed_oversample_range=SPEED_OVERSAMPLE_RANGE,
                 full_speed_range=FULL_SPEED_RANGE):
        self._lane_pool = lane_pool
        self._obs_pool = obs_pool
        self._reward_pool = reward_pool
        self._speed_oversample_frac = speed_oversample_frac
        self._speed_oversample_range = speed_oversample_range
        self._full_speed_range = full_speed_range

        super().__init__(
            lane_width_ft=random.choice(lane_pool),
            num_obstacles=random.choice(obs_pool),
            reward_weights=random.choice(reward_pool),
        )

    def _sample_speed_range(self):
        if random.random() < self._speed_oversample_frac:
            return list(self._speed_oversample_range)
        return list(self._full_speed_range)

    def reset(self, seed=None, options=None):
        lw = random.choice(self._lane_pool)
        no = random.choice(self._obs_pool)
        rw = random.choice(self._reward_pool)

        # Reinitialise in-place: rebuilds lane, obstacles, sim cleanly.
        CarlosGymEnv.__init__(self, lane_width_ft=lw, num_obstacles=no, reward_weights=rw)

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.current_step = 0

        self.sim.sim_random_reset(speed_range=self._sample_speed_range())
        obs = self._get_observation()
        return obs, {}


def main():
    print("=" * 68)
    print("  PPO STAGE 4 RETRAINING — speed-zone oversampling")
    print(f"  Base checkpoint  : {BASE_CHECKPOINT}.zip")
    print(f"  Additional steps : {ADDITIONAL_TIMESTEPS:,}")
    print(f"  Speed mix        : {SPEED_OVERSAMPLE_FRAC * 100:.0f}% in "
          f"{SPEED_OVERSAMPLE_RANGE} mph, "
          f"{(1 - SPEED_OVERSAMPLE_FRAC) * 100:.0f}% uniform in {FULL_SPEED_RANGE} mph")
    print(f"  Geometry pool    : lane_widths={STAGE3_LANE_WIDTHS}, "
          f"obs_counts={STAGE3_OBS_COUNTS} (unchanged from Stage3_Hard)")
    print("=" * 68)

    vec_env = make_vec_env(lambda: Stage4SpeedExtEnv(), n_envs=1)

    model = PPO.load(BASE_CHECKPOINT, env=vec_env)
    # Stage3 was trained with tensorboard_log set; tensorboard isn't installed
    # in this venv, so disable logging rather than pull in a new dependency.
    model.tensorboard_log = None

    checkpoint_dir = os.path.join(ROOT_DIR, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_cb = CheckpointCallback(
        save_freq=CHECKPOINT_SAVE_FREQ,
        save_path=checkpoint_dir,
        name_prefix="ppo_Stage4b_SpeedExt_150k",
    )

    model.learn(
        total_timesteps=ADDITIONAL_TIMESTEPS,
        callback=checkpoint_cb,
        reset_num_timesteps=False,
    )

    total_steps = BASE_CHECKPOINT_STEPS + ADDITIONAL_TIMESTEPS
    total_steps_k = round(total_steps / 1000)

    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    out_path = os.path.join(
        models_dir, f"ppo_carlos_stage4b_speed_ext_{ADDITIONAL_TIMESTEPS // 1000}k"
    )
    model.save(out_path)

    vec_env.close()

    print("=" * 68)
    print(f"  Training complete. Total steps: {total_steps:,}")
    print(f"  Saved: {out_path}.zip")
    print("=" * 68)


if __name__ == "__main__":
    main()
