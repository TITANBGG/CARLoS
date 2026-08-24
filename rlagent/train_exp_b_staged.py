"""
train_exp_b_staged.py — Experiment B: staged speed extension.

train_stage4.py jumps straight from Stage3_Hard (speed range [10, 75] mph,
uniform) to oversampling the [18, 30] mph failure zone in one shot. This
script instead builds a "bridge" in two phases so the policy is never asked
to generalise across too wide a speed jump at once:

  Phase 1 (50k steps):  70% of episodes drawn from [15, 22] mph, 30% from
                         the full [10, 75] mph range.
  Phase 2 (100k steps): 70% of episodes drawn from [20, 28] mph, 30% from
                         the full [10, 75] mph range.

Both phases start from the same Stage3_Hard_282k checkpoint used by
train_stage4.py; Phase 2 picks up exactly where Phase 1 left off (the
model's optimizer state and timestep counter carry forward — the second
model.learn() call uses reset_num_timesteps=False).

Note on the speed mix: Stage4SpeedExtEnv (train_stage4.py) reads its
oversample frac/range from constructor defaults that are bound to the
module-level globals at class-definition time, so reassigning those
globals *after* the class is defined has no effect on envs already built
from it. To actually change the mix between phases, we build a fresh
env (and vec_env) per phase with the phase's frac/range passed explicitly,
then hand it to the model via model.set_env() before the next learn() call.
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

# Same geometry pool Stage3_Hard / train_stage4.py trained on — held fixed.
STAGE3_LANE_WIDTHS = [14, 12, 11, 10]
STAGE3_OBS_COUNTS = [4, 6, 8, 10]

FULL_SPEED_RANGE = (10.0, 75.0)

PHASE1_TIMESTEPS = 50_000
PHASE1_SPEED_OVERSAMPLE_FRAC = 0.7
PHASE1_SPEED_OVERSAMPLE_RANGE = (15.0, 22.0)

PHASE2_TIMESTEPS = 100_000
PHASE2_SPEED_OVERSAMPLE_FRAC = 0.7
PHASE2_SPEED_OVERSAMPLE_RANGE = (20.0, 28.0)

BASE_CHECKPOINT_STEPS = 282272
BASE_CHECKPOINT = os.path.join(
    ROOT_DIR, "checkpoints", f"ppo_Stage3_Hard_{BASE_CHECKPOINT_STEPS}_steps"
)
CHECKPOINT_SAVE_FREQ = 10_000


class StagedSpeedExtEnv(CarlosGymEnv):
    """
    CarlosGymEnv with the Stage3_Hard geometry pool, but with the initial
    episode speed drawn from a mixture: speed_oversample_frac of episodes
    sample from speed_oversample_range (the current bridge/extension zone),
    the rest sample uniformly from the full full_speed_range.

    Mirrors Stage4SpeedExtEnv in train_stage4.py, except the oversample
    frac/range are always passed explicitly (never relied on as mutable
    module globals) so each phase can build its own env cleanly.
    """

    def __init__(self, lane_pool=STAGE3_LANE_WIDTHS, obs_pool=STAGE3_OBS_COUNTS,
                 reward_pool=REWARD_POOL,
                 speed_oversample_frac=0.7,
                 speed_oversample_range=(15.0, 22.0),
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


def make_phase_env(speed_oversample_frac, speed_oversample_range):
    return make_vec_env(
        lambda: StagedSpeedExtEnv(
            speed_oversample_frac=speed_oversample_frac,
            speed_oversample_range=speed_oversample_range,
        ),
        n_envs=1,
    )


def main():
    print("=== Experiment B: Staged Speed Extension ===")
    print("=" * 68)
    print(f"  Base checkpoint  : {BASE_CHECKPOINT}.zip")
    print(f"  Phase 1          : {PHASE1_TIMESTEPS:,} steps, "
          f"{PHASE1_SPEED_OVERSAMPLE_FRAC * 100:.0f}% in {PHASE1_SPEED_OVERSAMPLE_RANGE} mph, "
          f"{(1 - PHASE1_SPEED_OVERSAMPLE_FRAC) * 100:.0f}% uniform in {FULL_SPEED_RANGE} mph")
    print(f"  Phase 2          : {PHASE2_TIMESTEPS:,} steps, "
          f"{PHASE2_SPEED_OVERSAMPLE_FRAC * 100:.0f}% in {PHASE2_SPEED_OVERSAMPLE_RANGE} mph, "
          f"{(1 - PHASE2_SPEED_OVERSAMPLE_FRAC) * 100:.0f}% uniform in {FULL_SPEED_RANGE} mph")
    print(f"  Geometry pool    : lane_widths={STAGE3_LANE_WIDTHS}, "
          f"obs_counts={STAGE3_OBS_COUNTS} (unchanged from Stage3_Hard)")
    print("=" * 68)

    checkpoint_dir = os.path.join(ROOT_DIR, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # --- Phase 1: 15-22 mph bridge zone -------------------------------------
    print("Phase 1: 50k steps targeting 15-22 mph bridge zone")
    phase1_env = make_phase_env(PHASE1_SPEED_OVERSAMPLE_FRAC, PHASE1_SPEED_OVERSAMPLE_RANGE)

    model = PPO.load(BASE_CHECKPOINT, env=phase1_env)
    # Stage3 was trained with tensorboard_log set; tensorboard isn't installed
    # in this venv, so disable logging rather than pull in a new dependency.
    model.tensorboard_log = None

    phase1_checkpoint_cb = CheckpointCallback(
        save_freq=CHECKPOINT_SAVE_FREQ,
        save_path=checkpoint_dir,
        name_prefix="ppo_ExpB_Staged_Phase1",
    )

    model.learn(
        total_timesteps=PHASE1_TIMESTEPS,
        callback=phase1_checkpoint_cb,
        reset_num_timesteps=False,
    )

    phase1_env.close()

    # --- Phase 2: 20-28 mph extension zone ----------------------------------
    print("Phase 2: 100k steps targeting 20-28 mph extension zone")
    phase2_env = make_phase_env(PHASE2_SPEED_OVERSAMPLE_FRAC, PHASE2_SPEED_OVERSAMPLE_RANGE)
    model.set_env(phase2_env)

    phase2_checkpoint_cb = CheckpointCallback(
        save_freq=CHECKPOINT_SAVE_FREQ,
        save_path=checkpoint_dir,
        name_prefix="ppo_ExpB_Staged_Phase2",
    )

    model.learn(
        total_timesteps=PHASE2_TIMESTEPS,
        callback=phase2_checkpoint_cb,
        reset_num_timesteps=False,
    )

    total_added_steps = PHASE1_TIMESTEPS + PHASE2_TIMESTEPS
    total_steps = BASE_CHECKPOINT_STEPS + total_added_steps

    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    out_path = os.path.join(models_dir, "ppo_carlos_exp_b_staged_150k")
    model.save(out_path)

    phase2_env.close()

    print("=" * 68)
    print(f"  Training complete. Total steps: {total_steps:,} "
          f"(base {BASE_CHECKPOINT_STEPS:,} + {total_added_steps:,} staged)")
    print(f"  Saved: {out_path}.zip")
    print("=" * 68)


if __name__ == "__main__":
    main()

# Run: export SDL_VIDEODRIVER=dummy PYTHONPATH=/mnt/c/Users/lucca/Documents/CARLoS-Agents && source ~/rl_venv313/bin/activate && python rlagent/train_exp_b_staged.py 2>&1 | tee /tmp/exp_b_training.log
