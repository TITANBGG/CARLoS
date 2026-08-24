"""
train_expe_extended_sensors.py — Extended sensor range (300 ft), normalised obs.

WHY
---
At 40 mph (58.7 ft/s, dt=0.1s), the vehicle covers 5.87 ft per step.  With
sensor_length=120 ft, it has only ~20 steps of lookahead at 40 mph.  The
Stage3 policy was trained almost entirely on 10-20 mph episodes, where 120 ft
gives 60-120 steps of lookahead.  At high speed the same geometry appears
"closer" (in steps of reaction time) than anything the policy ever trained on.

Extending to 300 ft gives:
  15 mph (22 fps): ~136 steps lookahead  (same as current 30-step scenarios)
  40 mph (58.7 fps): ~51 steps lookahead  (enough to steer a correction)
  75 mph (110 fps): ~27 steps lookahead  (minimal but nonzero)

Crucially, extended sensors also let the policy see obstacles much earlier in
high-speed episodes, before the reading goes critically low and triggers the
overcorrection reflex.

DESIGN DECISIONS
----------------
1. Normalised obs: raw_dist / sensor_length → [0, 1].  This is essential
   because Stage3's obs was [0, 120] (raw feet).  A 300-ft env would produce
   [0, 300] values which are far outside the Stage3 distribution.  By
   normalising, observations are always in [0, 1] regardless of sensor_length,
   and the policy can be compared cleanly across sensor lengths.

2. Speed obs appended (13D total).  This directly addresses the identifiability
   problem and is free to add.

3. SPS wrapper.  Keeps the action-space scaling benefit.

4. Full staged curriculum from scratch.  The normalised [0, 1] obs is so
   different from Stage3's [0, 120] raw-feet obs that weight bridging would
   require scaling of all hidden-layer gradients, which is not straightforward.
   A full fresh curriculum (Easy → Medium → Hard, ~400k steps) is cleaner
   and more reproducible.

STAGES
------
Stage 1: 100k steps.  Lane=14ft, obstacles=4.  10-30 mph range (easy).
Stage 2: 150k steps.  Lane=12ft, obstacles=6.  10-50 mph range (medium).
Stage 3: 250k steps.  Full pool.   10-75 mph with 70% oversampling [20,55] mph.
Total: 500k steps.  Saves a checkpoint every 50k steps.

Run
---
export SDL_VIDEODRIVER=dummy
export PYTHONPATH=/mnt/c/Users/lucca/Documents/CARLoS-Agents
source ~/rl_venv313/bin/activate
python rlagent/train_expe_extended_sensors.py 2>&1 | tee /tmp/expe_training.log

SEMBAS scan (after training):
python SEMBAS-RL/src/carlos_sembas_client.py \\
    --checkpoint CARLoS-Agents/models/ppo_carlos_expe_final.zip \\
    --algo ppo --sps --speed-aware \\
    --sensor-length 300
    # NOTE: add --sensor-length 300 flag to carlos_sembas_client.py
    # (see sembas_evaluator.py extension below)
"""

import os
import random

import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from rlagent.carlos_gym_env import CarlosGymEnv
from rlagent.speed_proportional_steering import SpeedProportionalSteeringEnv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# CONFIG
# =============================================================================

SENSOR_LENGTH_FT  = 300.0      # extended from 120 → 300 ft
MAX_SPEED_MPH     = 75.0
SPS_REFERENCE_SPEED = 15.0     # mph

MODEL_SAVE_NAME   = "ppo_carlos_expe"
CHECKPOINT_FREQ   = 50_000

# Staged curriculum step budgets
STAGE1_STEPS = 100_000
STAGE2_STEPS = 150_000
STAGE3_STEPS = 250_000

# Pools
EASY_LANE    = [14]
EASY_OBS     = [4]
EASY_SPEED   = (10.0, 30.0)

MED_LANE     = [14, 12]
MED_OBS      = [4, 6]
MED_SPEED    = (10.0, 50.0)

HARD_LANE    = [14, 12, 11, 10]
HARD_OBS     = [4, 6, 8, 10]
HARD_SPEED_FULL      = (10.0, 75.0)
HARD_SPEED_CEIL      = (20.0, 55.0)
HARD_OVERSAMPLE_FRAC = 0.70

REWARD_POOL  = [
    {'in_lane': 1.0, 'in_motion': 0.5,  'collision': -10.0, 'out_lane':  -5.0},
    {'in_lane': 1.0, 'in_motion': 1.0,  'collision':  -5.0, 'out_lane':  -2.0},
    {'in_lane': 2.0, 'in_motion': 0.3,  'collision': -50.0, 'out_lane': -20.0},
]


# =============================================================================
# EXTENDED-SENSOR + SPEED-AWARE + NORMALISED OBSERVATION ENV
# =============================================================================

class ExtendedSensorEnv(gym.ObservationWrapper):
    """
    Wraps CarlosGymEnv to:
      1. Override sensor_length on the SensorArray to SENSOR_LENGTH_FT.
      2. Normalise each sensor reading: obs[i] = raw_dist_ft / SENSOR_LENGTH_FT.
      3. Append normalised vehicle speed: obs[12] = speed_mph / MAX_SPEED_MPH.
    Result: 13D observation, all values in [0, 1].
    """

    def __init__(self, env, sensor_length_ft=SENSOR_LENGTH_FT):
        super().__init__(env)
        self.sensor_length_ft = sensor_length_ft

        # Patch every sensor's sensor_length so the raycasts reach further.
        for sensor in env.unwrapped.sensor_array.sensors:
            sensor.sensor_length = sensor_length_ft

        # 13D obs space: [0, 1] for all dims
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(13,), dtype=np.float32
        )

    def observation(self, obs_raw):
        # obs_raw is 12D raw feet from CarlosGymEnv._get_observation()
        norm_sensors = np.array(obs_raw, dtype=np.float32) / self.sensor_length_ft
        speed_norm   = float(np.clip(
            self.env.unwrapped.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0
        ))
        return np.append(norm_sensors, speed_norm).astype(np.float32)

    def reset(self, seed=None, options=None):
        # Re-patch sensors after reset (base env re-creates sensor array in __init__)
        for sensor in self.env.unwrapped.sensor_array.sensors:
            sensor.sensor_length = self.sensor_length_ft
        obs_raw, info = self.env.reset(seed=seed, options=options)
        return self.observation(obs_raw), info


class ExpEEnv(gym.Wrapper):
    """
    Full ExpE environment: ExtendedSensorEnv + SPS + biased curriculum reset.
    Accepts stage config at construction so we can swap stages mid-training.
    """

    def __init__(self, lane_pool, obs_pool, speed_range, oversample_frac=0.0,
                 oversample_range=None):
        self.lane_pool       = lane_pool
        self.obs_pool        = obs_pool
        self.speed_range     = speed_range          # (lo, hi) default
        self.oversample_frac = oversample_frac
        self.oversample_range = oversample_range    # (lo, hi) when oversampling

        base = CarlosGymEnv(
            lane_width_ft=random.choice(lane_pool),
            num_obstacles=random.choice(obs_pool),
            reward_weights=random.choice(REWARD_POOL),
        )
        ext  = ExtendedSensorEnv(base, sensor_length_ft=SENSOR_LENGTH_FT)
        sps  = SpeedProportionalSteeringEnv(ext, reference_speed_mph=SPS_REFERENCE_SPEED)
        super().__init__(sps)

    def _sample_speed(self):
        if self.oversample_frac > 0.0 and random.random() < self.oversample_frac:
            lo, hi = self.oversample_range
        else:
            lo, hi = self.speed_range
        return random.uniform(lo, hi)

    def reset(self, seed=None, options=None):
        lw  = random.choice(self.lane_pool)
        n_o = random.choice(self.obs_pool)
        rw  = random.choice(REWARD_POOL)

        # Re-initialise base env in-place
        # wrapper stack: self.env = SPS, self.env.env = ExtSensor, self.env.env.env = CarlosGymEnv
        base_env = self.env.env.env
        CarlosGymEnv.__init__(base_env, lane_width_ft=lw, num_obstacles=n_o,
                               reward_weights=rw)

        # Re-patch sensors (CarlosGymEnv.__init__ creates a new SensorArray)
        for sensor in base_env.sensor_array.sensors:
            sensor.sensor_length = SENSOR_LENGTH_FT

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        base_env.current_step = 0
        spd = self._sample_speed()
        base_env.sim.sim_random_reset(speed_range=[spd, spd + 0.01])

        # Build 13D obs manually (bypassed the wrapper chain)
        obs_raw = base_env._get_observation()
        norm_sensors = np.array(obs_raw, dtype=np.float32) / SENSOR_LENGTH_FT
        speed_norm   = float(np.clip(
            base_env.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0
        ))
        return np.append(norm_sensors, speed_norm).astype(np.float32), {}


# =============================================================================
# STAGED TRAINING
# =============================================================================

def make_stage_env(stage: int) -> ExpEEnv:
    if stage == 1:
        return ExpEEnv(EASY_LANE, EASY_OBS, EASY_SPEED)
    elif stage == 2:
        return ExpEEnv(MED_LANE, MED_OBS, MED_SPEED)
    else:  # stage 3
        return ExpEEnv(HARD_LANE, HARD_OBS, HARD_SPEED_FULL,
                       oversample_frac=HARD_OVERSAMPLE_FRAC,
                       oversample_range=HARD_SPEED_CEIL)


def main():
    print("=== ExpE: Extended Sensors (300 ft) + Speed Obs (13D) + SPS ===")
    print(f"  Sensor length  : {SENSOR_LENGTH_FT} ft  (was 120 ft)")
    print(f"  Observation    : 13D  (normalised sensors + speed)")
    print(f"  SPS ref speed  : {SPS_REFERENCE_SPEED} mph")
    print(f"  Stage 1: {STAGE1_STEPS:,} steps  lane={EASY_LANE}  obs={EASY_OBS}  speed={EASY_SPEED}")
    print(f"  Stage 2: {STAGE2_STEPS:,} steps  lane={MED_LANE}  obs={MED_OBS}  speed={MED_SPEED}")
    print(f"  Stage 3: {STAGE3_STEPS:,} steps  full pool  {HARD_OVERSAMPLE_FRAC*100:.0f}% in {HARD_SPEED_CEIL} mph")
    print("=" * 64)

    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    # ── Stage 1 ─────────────────────────────────────────────────────────────
    print(f"\n── Stage 1: Easy  ({STAGE1_STEPS:,} steps) ──")
    env1 = make_stage_env(1)
    print(f"  obs={env1.observation_space.shape}  act={env1.action_space.shape}")

    model = PPO(
        "MlpPolicy", env1, verbose=1, tensorboard_log=None,
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
        policy_kwargs=dict(net_arch=[64, 64]),
    )

    cb1 = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ, save_path=models_dir,
        name_prefix=f"{MODEL_SAVE_NAME}_s1", verbose=1,
    )
    model.learn(total_timesteps=STAGE1_STEPS, callback=cb1, reset_num_timesteps=True)
    s1_path = os.path.join(models_dir, f"{MODEL_SAVE_NAME}_stage1.zip")
    model.save(s1_path)
    print(f"Stage 1 saved: {s1_path}")

    # ── Stage 2 ─────────────────────────────────────────────────────────────
    print(f"\n── Stage 2: Medium  ({STAGE2_STEPS:,} steps) ──")
    env2 = make_stage_env(2)
    model.set_env(env2)
    model.tensorboard_log = None

    cb2 = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ, save_path=models_dir,
        name_prefix=f"{MODEL_SAVE_NAME}_s2", verbose=1,
    )
    model.learn(total_timesteps=STAGE2_STEPS, callback=cb2, reset_num_timesteps=False)
    s2_path = os.path.join(models_dir, f"{MODEL_SAVE_NAME}_stage2.zip")
    model.save(s2_path)
    print(f"Stage 2 saved: {s2_path}")

    # ── Stage 3 ─────────────────────────────────────────────────────────────
    print(f"\n── Stage 3: Hard + speed ceiling bias  ({STAGE3_STEPS:,} steps) ──")
    env3 = make_stage_env(3)
    model.set_env(env3)
    model.tensorboard_log = None

    cb3 = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ, save_path=models_dir,
        name_prefix=f"{MODEL_SAVE_NAME}_s3", verbose=1,
    )
    model.learn(total_timesteps=STAGE3_STEPS, callback=cb3, reset_num_timesteps=False)
    final_path = os.path.join(models_dir, f"{MODEL_SAVE_NAME}_final.zip")
    model.save(final_path)
    print(f"\nTraining complete. Final model: {final_path}")

    print("\n── Verify observation range ──")
    env_test = make_stage_env(3)
    obs, _ = env_test.reset()
    print(f"  Obs shape: {obs.shape}")
    print(f"  Obs min={obs.min():.3f}  max={obs.max():.3f}  (expect [0,1])")
    action, _ = model.predict(obs, deterministic=True)
    print(f"  Action: {action.round(3)}")

    print("\nNext: SEMBAS scan")
    print(f"  # Add --sensor-length 300 support to carlos_sembas_client.py, then:")
    print(f"  python SEMBAS-RL/src/carlos_sembas_client.py \\")
    print(f"    --checkpoint {final_path} \\")
    print(f"    --algo ppo --sps --speed-aware --sensor-length 300")


if __name__ == "__main__":
    main()
