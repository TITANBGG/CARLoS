"""
train_expe_braking.py — Extended sensors (300 ft) + braking + normalised obs.

KEY CHANGES FROM ORIGINAL ExpE
-------------------------------
1. BRAKING ENABLED: throttle action [-1, 1] instead of [0, 1].
   The vehicle model already supports braking (max_breaking_fps2 = 15),
   but the original action space only allowed throttle >= 0.
   At high speed, the agent MUST be able to decelerate to survive.

2. Extended sensors: 300 ft (from 120 ft) — 2.5x more reaction time.

3. Normalised observations: [0, 1] for all dims (12 sensors + speed).

4. SPS wrapper for steering stability at speed.

5. Longer episodes: 400 steps (at 75 mph the agent covers ~2x more ground).

STAGES
------
Stage 1: 100k steps.  Lane=14ft, obstacles=4.  10-30 mph (easy).
Stage 2: 150k steps.  Lane=12ft, obstacles=6.  10-50 mph (medium).
Stage 3: 250k steps.  Full pool.  10-75 mph with 70% oversampling [20,55].
Total: 500k steps.
"""

import os
import sys
import random

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

# Add project root to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from rlagent.carlos_gym_env import CarlosGymEnv
from rlagent.speed_proportional_steering import SpeedProportionalSteeringEnv

# ===========================================================================
# CONFIG
# ===========================================================================

SENSOR_LENGTH_FT    = 300.0
MAX_SPEED_MPH       = 75.0
SPS_REFERENCE_SPEED = 15.0
MAX_ACCEL_MPH2      = 20.0
MAX_BRAKE_MPH2      = 15.0   # maps to negative acceleration

MODEL_SAVE_NAME     = "ppo_expe_braking"
CHECKPOINT_FREQ     = 50_000
MAX_EPISODE_STEPS   = 400    # longer episodes for high-speed runs

STAGE1_STEPS = 100_000
STAGE2_STEPS = 150_000
STAGE3_STEPS = 250_000

EASY_LANE  = [14]
EASY_OBS   = [4]
EASY_SPEED = (10.0, 30.0)

MED_LANE   = [14, 12]
MED_OBS    = [4, 6]
MED_SPEED  = (10.0, 50.0)

HARD_LANE  = [14, 12, 11, 10]
HARD_OBS   = [4, 6, 8, 10]
HARD_SPEED_FULL      = (10.0, 75.0)
HARD_SPEED_CEIL      = (20.0, 55.0)
HARD_OVERSAMPLE_FRAC = 0.70

REWARD_POOL = [
    {'in_lane': 1.0, 'in_motion': 0.5,  'collision': -10.0, 'out_lane':  -5.0},
    {'in_lane': 1.0, 'in_motion': 1.0,  'collision':  -5.0, 'out_lane':  -2.0},
    {'in_lane': 2.0, 'in_motion': 0.3,  'collision': -50.0, 'out_lane': -20.0},
]


# ===========================================================================
# BRAKING-ENABLED ACTION WRAPPER
# ===========================================================================

class BrakingActionWrapper(gym.ActionWrapper):
    """
    Remaps the throttle dimension from [0, 1] -> [0, max_accel]
    to [-1, 1] -> [-max_brake, +max_accel].

    The base CarlosGymEnv has action_space = Box([-1, 0], [1, 1]).
    This wrapper changes it to Box([-1, -1], [1, 1]) and remaps
    action[1] from [-1, 1] to the appropriate acceleration range.
    """

    def __init__(self, env, max_accel_mph2=MAX_ACCEL_MPH2,
                 max_brake_mph2=MAX_BRAKE_MPH2):
        super().__init__(env)
        self.max_accel_mph2 = max_accel_mph2
        self.max_brake_mph2 = max_brake_mph2
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
        )

    def action(self, action):
        steering = action[0]
        throttle_norm = float(action[1])  # in [-1, 1]

        if throttle_norm >= 0:
            accel = throttle_norm * self.max_accel_mph2
        else:
            accel = throttle_norm * self.max_brake_mph2

        # Pack back into the format CarlosGymEnv.step() expects.
        # We need to bypass the original throttle mapping, so we override
        # the acceleration directly.
        return np.array([steering, accel / self.max_accel_mph2],
                        dtype=np.float32)

    def step(self, action):
        """Override step to inject braking directly into the sim."""
        steering_norm = float(action[0])
        throttle_norm = float(action[1])  # in [-1, 1]

        max_steering_rad = np.pi / 4

        if throttle_norm >= 0:
            accel_mph2 = throttle_norm * self.max_accel_mph2
        else:
            accel_mph2 = throttle_norm * self.max_brake_mph2

        steering_rad = steering_norm * max_steering_rad

        base_env = self.env
        # Walk to the unwrapped CarlosGymEnv
        while hasattr(base_env, 'env') and not isinstance(base_env, CarlosGymEnv):
            base_env = base_env.env

        base_env.current_step += 1

        active_rw = base_env._reward_weights

        reward = base_env.sim.sim_step_rl(
            external_action=(steering_rad, accel_mph2),
            reward_weights=active_rw,
        )
        obs = base_env._get_observation()

        _, in_lane, in_motion = base_env.sim.get_sim_status()
        collision = getattr(base_env.sim, '_collision', False)
        vehicle_pos = (base_env.vehicle.center_point.x,
                       base_env.vehicle.center_point.y)
        safety_margin = base_env.calculate_safety_margin(vehicle_pos, in_lane)

        terminated = collision or not in_lane or not in_motion
        truncated = (base_env.current_step >= base_env.max_steps) and not terminated

        if truncated:
            terminal_event = 'truncated'
        elif collision:
            terminal_event = 'collision'
        elif not in_lane:
            terminal_event = 'lane_violation'
        elif not in_motion:
            terminal_event = 'stopped'
        else:
            terminal_event = None

        info = {
            'in_lane': in_lane,
            'in_motion': in_motion,
            'collision': collision,
            'position': vehicle_pos,
            'safety_margin': safety_margin,
            'terminal_event': terminal_event,
        }
        return obs, reward, terminated, truncated, info


# ===========================================================================
# EXTENDED SENSOR + NORMALISED OBS WRAPPER
# ===========================================================================

class ExtendedSensorEnv(gym.ObservationWrapper):
    """
    1. Override sensor_length to SENSOR_LENGTH_FT (300 ft).
    2. Normalise sensor readings: raw / sensor_length -> [0, 1].
    3. Append normalised speed: speed_mph / MAX_SPEED_MPH.
    Result: 13D observation, all [0, 1].
    """

    def __init__(self, env, sensor_length_ft=SENSOR_LENGTH_FT):
        super().__init__(env)
        self.sensor_length_ft = sensor_length_ft
        self._patch_sensors(env)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(13,), dtype=np.float32
        )

    def _patch_sensors(self, env):
        base = env
        while hasattr(base, 'env'):
            base = base.env
        for sensor in base.sensor_array.sensors:
            sensor.sensor_length = self.sensor_length_ft

    def observation(self, obs_raw):
        norm_sensors = np.array(obs_raw, dtype=np.float32) / self.sensor_length_ft
        base = self.env
        while hasattr(base, 'env'):
            base = base.env
        speed_norm = float(np.clip(base.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0))
        return np.append(norm_sensors, speed_norm).astype(np.float32)

    def reset(self, seed=None, options=None):
        self._patch_sensors(self.env)
        obs_raw, info = self.env.reset(seed=seed, options=options)
        return self.observation(obs_raw), info


# ===========================================================================
# FULL EXPERIMENT ENV
# ===========================================================================

class ExpEBrakingEnv(gym.Wrapper):
    """
    Full env stack: CarlosGymEnv -> BrakingAction -> ExtendedSensor -> SPS.
    Accepts stage config for curriculum switching.
    """

    def __init__(self, lane_pool, obs_pool, speed_range, oversample_frac=0.0,
                 oversample_range=None, max_steps=MAX_EPISODE_STEPS):
        self.lane_pool = lane_pool
        self.obs_pool = obs_pool
        self.speed_range = speed_range
        self.oversample_frac = oversample_frac
        self.oversample_range = oversample_range
        self._max_steps = max_steps

        base = CarlosGymEnv(
            lane_width_ft=random.choice(lane_pool),
            num_obstacles=random.choice(obs_pool),
            reward_weights=random.choice(REWARD_POOL),
        )
        base.max_steps = max_steps
        braking = BrakingActionWrapper(base)
        ext = ExtendedSensorEnv(braking, sensor_length_ft=SENSOR_LENGTH_FT)
        sps = SpeedProportionalSteeringEnv(ext, reference_speed_mph=SPS_REFERENCE_SPEED)
        super().__init__(sps)

    def _sample_speed(self):
        if self.oversample_frac > 0 and random.random() < self.oversample_frac:
            lo, hi = self.oversample_range
        else:
            lo, hi = self.speed_range
        return random.uniform(lo, hi)

    def _get_base_env(self):
        """Walk wrapper chain to get the CarlosGymEnv."""
        env = self.env
        while hasattr(env, 'env'):
            env = env.env
        return env

    def reset(self, seed=None, options=None):
        lw = random.choice(self.lane_pool)
        n_o = random.choice(self.obs_pool)
        rw = random.choice(REWARD_POOL)

        base_env = self._get_base_env()
        CarlosGymEnv.__init__(base_env, lane_width_ft=lw, num_obstacles=n_o,
                              reward_weights=rw)
        base_env.max_steps = self._max_steps

        # Re-patch sensors after re-init
        for sensor in base_env.sensor_array.sensors:
            sensor.sensor_length = SENSOR_LENGTH_FT

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        base_env.current_step = 0
        spd = self._sample_speed()
        base_env.sim.sim_random_reset(speed_range=[spd, spd + 0.01])

        # Build 13D obs
        obs_raw = base_env._get_observation()
        norm_sensors = np.array(obs_raw, dtype=np.float32) / SENSOR_LENGTH_FT
        speed_norm = float(np.clip(base_env.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0))
        return np.append(norm_sensors, speed_norm).astype(np.float32), {}


# ===========================================================================
# STAGED TRAINING
# ===========================================================================

def make_env(stage: int) -> ExpEBrakingEnv:
    if stage == 1:
        return ExpEBrakingEnv(EASY_LANE, EASY_OBS, EASY_SPEED)
    elif stage == 2:
        return ExpEBrakingEnv(MED_LANE, MED_OBS, MED_SPEED)
    else:
        return ExpEBrakingEnv(HARD_LANE, HARD_OBS, HARD_SPEED_FULL,
                              oversample_frac=HARD_OVERSAMPLE_FRAC,
                              oversample_range=HARD_SPEED_CEIL)


def main():
    print("=" * 70)
    print("ExpE+Braking: Extended Sensors (300ft) + Braking + Normalised Obs")
    print("=" * 70)
    print(f"  Sensor length  : {SENSOR_LENGTH_FT} ft  (was 120 ft)")
    print(f"  Observation    : 13D  [0,1] (normalised sensors + speed)")
    print(f"  Action space   : steering [-1,1], throttle [-1,1] (BRAKING ENABLED)")
    print(f"  SPS ref speed  : {SPS_REFERENCE_SPEED} mph")
    print(f"  Max episode    : {MAX_EPISODE_STEPS} steps")
    print(f"  Stage 1: {STAGE1_STEPS:,} steps  lane={EASY_LANE}  obs={EASY_OBS}")
    print(f"  Stage 2: {STAGE2_STEPS:,} steps  lane={MED_LANE}  obs={MED_OBS}")
    print(f"  Stage 3: {STAGE3_STEPS:,} steps  full pool")
    print("=" * 70)

    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    tb_dir = os.path.join(ROOT_DIR, "expe_braking_tensorboard")
    os.makedirs(tb_dir, exist_ok=True)

    # -- Stage 1 --
    print(f"\n-- Stage 1: Easy ({STAGE1_STEPS:,} steps) --")
    env1 = make_env(1)
    print(f"  obs={env1.observation_space}  act={env1.action_space}")

    model = PPO(
        "MlpPolicy", env1, verbose=1,
        tensorboard_log=tb_dir,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[128, 128]),
    )

    cb1 = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ, save_path=models_dir,
        name_prefix=f"{MODEL_SAVE_NAME}_s1", verbose=1,
    )
    model.learn(total_timesteps=STAGE1_STEPS, callback=cb1,
                reset_num_timesteps=True, tb_log_name="expe_braking_s1")
    s1_path = os.path.join(models_dir, f"{MODEL_SAVE_NAME}_stage1.zip")
    model.save(s1_path)
    print(f"Stage 1 saved: {s1_path}")

    # -- Stage 2 --
    print(f"\n-- Stage 2: Medium ({STAGE2_STEPS:,} steps) --")
    env2 = make_env(2)
    model.set_env(env2)

    cb2 = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ, save_path=models_dir,
        name_prefix=f"{MODEL_SAVE_NAME}_s2", verbose=1,
    )
    model.learn(total_timesteps=STAGE2_STEPS, callback=cb2,
                reset_num_timesteps=False, tb_log_name="expe_braking_s2")
    s2_path = os.path.join(models_dir, f"{MODEL_SAVE_NAME}_stage2.zip")
    model.save(s2_path)
    print(f"Stage 2 saved: {s2_path}")

    # -- Stage 3 --
    print(f"\n-- Stage 3: Hard ({STAGE3_STEPS:,} steps) --")
    env3 = make_env(3)
    model.set_env(env3)

    cb3 = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ, save_path=models_dir,
        name_prefix=f"{MODEL_SAVE_NAME}_s3", verbose=1,
    )
    model.learn(total_timesteps=STAGE3_STEPS, callback=cb3,
                reset_num_timesteps=False, tb_log_name="expe_braking_s3")
    final_path = os.path.join(models_dir, f"{MODEL_SAVE_NAME}_final.zip")
    model.save(final_path)
    print(f"\nTraining complete. Final model: {final_path}")

    # -- Verify --
    print("\n-- Verify observation/action range --")
    env_test = make_env(3)
    obs, _ = env_test.reset()
    print(f"  Obs shape: {obs.shape}")
    print(f"  Obs min={obs.min():.3f}  max={obs.max():.3f}  (expect [0,1])")
    action, _ = model.predict(obs, deterministic=True)
    print(f"  Action: {action.round(3)}  (expect steering+throttle in [-1,1])")


if __name__ == "__main__":
    main()
