"""
train_sps_ppo.py — PPO with Speed-Proportional Steering (SPS) + biased curriculum.

WHY THIS EXPERIMENT
-------------------
Eight prior experiments (Stage3, Stage4, Stage4b, ExpA, ExpB, ExpC, SAC-500k,
SPS-inference) all failed to push the speed ceiling above ~20 mph. The
inference-time diagnostic revealed TWO coupled failure modes:

  1. Steering overcorrection: at high speed the same steering angle causes more
     lateral displacement per step. The agent applies low-speed reflexes and
     exits the lane.
  2. Missing braking: the agent outputs positive acceleration at 40+ mph
     instead of braking, making things worse.

Both failures share a root cause: the policy was trained almost exclusively on
10-20 mph episodes and never learned high-speed dynamics. Applying the SPS
wrapper at inference only doesn't help because the policy also needs to learn
to brake — which requires actually training on high-speed episodes.

THIS EXPERIMENT
---------------
  • Environment: CarlosGymEnv wrapped with SpeedProportionalSteeringEnv.
    Steering is pre-scaled by (15 / current_speed), clamped to [0.15, 1.0].
    The policy co-learns to output appropriately scaled commands.
  • Curriculum: 70% of episodes start in [20, 55] mph (extended ceiling zone),
    30% from full [10, 75] mph. Higher target zone than Stage4 (was [18,30]).
  • Algorithm: PPO, continued from Stage3-Hard (12D obs unchanged — SPS does
    not change the observation space, only the action mapping).
  • 500k additional steps with SPS active throughout.

The key hypothesis: a policy trained with SPS from Stage3 will learn to:
  a) Output larger steering values that, after SPS scaling, produce appropriate
     lane correction at high speed.
  b) Learn negative acceleration (braking) in high-speed episodes.
  c) Pass SEMBAS-scanned scenarios above 20 mph for the first time.

Run
---
export SDL_VIDEODRIVER=dummy
export PYTHONPATH=/mnt/c/Users/lucca/Documents/CARLoS-Agents
source ~/rl_venv313/bin/activate
python rlagent/train_sps_ppo.py 2>&1 | tee /tmp/sps_ppo_training.log
"""

import os
import random

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from rlagent.carlos_gym_env import CarlosGymEnv
from rlagent.speed_proportional_steering import SpeedProportionalSteeringEnv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# CONFIG
# =============================================================================

# Start from Stage3-Hard: good lane-following baseline, 12D obs matches SPS env
STAGE3_CHECKPOINT = os.path.join(
    ROOT_DIR, "checkpoints", "ppo_Stage3_Hard_282272_steps.zip"
)

# Curriculum pools (same as Stage4/ExpA for comparability)
LANE_POOL   = [14, 12, 11, 10]
OBS_POOL    = [4, 6, 8, 10]
REWARD_POOL = [
    {'in_lane':  1.0, 'in_motion':  0.5, 'collision': -10.0, 'out_lane':  -5.0},
    {'in_lane':  1.0, 'in_motion':  1.0, 'collision':  -5.0, 'out_lane':  -2.0},
    {'in_lane':  2.0, 'in_motion':  0.3, 'collision': -50.0, 'out_lane': -20.0},
]

# Extended speed ceiling zone: 70% in [20, 55] mph, 30% full [10, 75] mph
# (wider than Stage4's [18,30] zone — we want to push further)
SPEED_OVERSAMPLE_FRAC  = 0.70
SPEED_OVERSAMPLE_RANGE = (20.0, 55.0)
FULL_SPEED_RANGE       = (10.0, 75.0)

# SPS reference speed: midpoint of the policy's original training distribution
SPS_REFERENCE_SPEED_MPH = 15.0

TOTAL_TIMESTEPS       = 500_000
CHECKPOINT_SAVE_FREQ  = 50_000

MODEL_SAVE_NAME = "ppo_carlos_sps_500k"


# =============================================================================
# COMBINED ENVIRONMENT: SPS wrapper + biased speed curriculum
# =============================================================================

class SPSBiasedEnv(SpeedProportionalSteeringEnv):
    """
    SpeedProportionalSteeringEnv + biased speed curriculum reset().

    Composition:
      CarlosGymEnv  →  SpeedProportionalSteeringEnv  (action scaling)
                       ↑ SPSBiasedEnv adds biased reset() on top

    The observation space is unchanged (12D) — SPS only touches actions,
    so Stage3's 12D policy loads directly without architectural changes.
    """

    def __init__(
        self,
        lane_pool=LANE_POOL,
        obs_pool=OBS_POOL,
        reward_pool=REWARD_POOL,
        speed_oversample_frac=SPEED_OVERSAMPLE_FRAC,
        speed_oversample_range=SPEED_OVERSAMPLE_RANGE,
        full_speed_range=FULL_SPEED_RANGE,
        reference_speed_mph=SPS_REFERENCE_SPEED_MPH,
    ):
        self._lane_pool            = lane_pool
        self._obs_pool             = obs_pool
        self._reward_pool          = reward_pool
        self._speed_oversample_frac  = speed_oversample_frac
        self._speed_oversample_range = speed_oversample_range
        self._full_speed_range       = full_speed_range

        base_env = CarlosGymEnv(
            lane_width_ft=random.choice(lane_pool),
            num_obstacles=random.choice(obs_pool),
            reward_weights=random.choice(reward_pool),
        )
        super().__init__(base_env, reference_speed_mph=reference_speed_mph)

    def _sample_speed_range(self):
        if random.random() < self._speed_oversample_frac:
            return list(self._speed_oversample_range)
        return list(self._full_speed_range)

    def reset(self, seed=None, options=None):
        lw = random.choice(self._lane_pool)
        no = random.choice(self._obs_pool)
        rw = random.choice(self._reward_pool)

        # Reinitialise the base CarlosGymEnv in place
        CarlosGymEnv.__init__(
            self.env, lane_width_ft=lw, num_obstacles=no, reward_weights=rw
        )

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.env.current_step = 0
        self.env.sim.sim_random_reset(speed_range=self._sample_speed_range())
        return self.env._get_observation(), {}


# =============================================================================
# TRAINING
# =============================================================================

def main():
    print("=== PPO + Speed-Proportional Steering Training ===")
    print(f"  Base checkpoint  : Stage3-Hard-282k")
    print(f"  SPS ref speed    : {SPS_REFERENCE_SPEED_MPH} mph")
    print(f"  Speed curriculum : {SPEED_OVERSAMPLE_FRAC*100:.0f}% in "
          f"{SPEED_OVERSAMPLE_RANGE} mph, "
          f"{(1-SPEED_OVERSAMPLE_FRAC)*100:.0f}% in {FULL_SPEED_RANGE} mph")
    print(f"  Total timesteps  : {TOTAL_TIMESTEPS:,}")
    print("=" * 60)

    env = SPSBiasedEnv()

    print(f"Loading Stage3 checkpoint: {STAGE3_CHECKPOINT}")
    model = PPO.load(STAGE3_CHECKPOINT, env=env)
    model.tensorboard_log = None  # checkpoint was saved with tb logging; disable it
    print(f"Loaded. Policy: {model.policy.__class__.__name__}  "
          f"obs={env.observation_space.shape}  act={env.action_space.shape}")

    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    checkpoint_cb = CheckpointCallback(
        save_freq=CHECKPOINT_SAVE_FREQ,
        save_path=models_dir,
        name_prefix=MODEL_SAVE_NAME,
        verbose=1,
    )

    print(f"\nStarting training for {TOTAL_TIMESTEPS:,} steps...")
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=checkpoint_cb,
        reset_num_timesteps=False,  # continue step count from Stage3
    )

    final_path = os.path.join(models_dir, f"{MODEL_SAVE_NAME}_final.zip")
    model.save(final_path)
    print(f"\nTraining complete. Final model saved: {final_path}")
    print("\nNext step: run SEMBAS scan with --sps flag to measure boundary shift.")
    print(f"  python SEMBAS-RL/src/carlos_sembas_client.py \\")
    print(f"    --checkpoint {final_path} \\")
    print(f"    --algo ppo \\")
    print(f"    --sps")


if __name__ == "__main__":
    main()
