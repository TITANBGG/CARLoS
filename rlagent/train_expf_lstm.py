"""
train_expf_lstm.py — LSTM (RecurrentPPO) + Extended sensors + Braking.

WHY LSTM
--------
A feedforward policy sees one observation per step and cannot distinguish
"obstacle far away at high speed" from "obstacle far away at low speed".
Even with speed appended (ExpD), the policy has no memory of how quickly
sensor readings are changing, so it cannot learn anticipatory braking.

An LSTM maintains hidden state across timesteps and can learn:
  - Rate of change of sensor readings -> "closing fast, brake now"
  - Speed trajectory -> "accelerating into danger zone"
  - Joint (speed, sensor_trend) -> decelerate-and-steer vs steer-only

ARCHITECTURE
------------
  sb3-contrib RecurrentPPO with MlpLstmPolicy:
    MLP feature extractor (128) -> LSTM (128 hidden) -> actor/critic heads

  Same env stack as ExpE+Braking:
    CarlosGymEnv -> BrakingAction -> ExtendedSensor (300ft) -> SPS

  13D observation [0,1]: 12 normalised sensors + speed
  2D action [-1,1]: steering + throttle (braking enabled)
  400 steps max episode length

STAGES
------
Stage 1: 100k steps.  Easy (wide lane, few obstacles, 10-30 mph).
Stage 2: 150k steps.  Medium (mixed lanes, 10-50 mph).
Stage 3: 250k steps.  Hard (full pool, 10-75 mph, 70% oversample [20,55]).
Total: 500k steps.
"""

import os
import sys
import random

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import CheckpointCallback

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
MAX_BRAKE_MPH2      = 15.0

MODEL_SAVE_NAME     = "rppo_expf_lstm"
CHECKPOINT_FREQ     = 50_000
MAX_EPISODE_STEPS   = 400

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
# BRAKING ACTION WRAPPER (same as ExpE+Braking)
# ===========================================================================

class BrakingActionWrapper(gym.ActionWrapper):
    """Remaps throttle from [0,1] to [-1,1] enabling braking."""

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
        throttle_norm = float(action[1])
        if throttle_norm >= 0:
            accel = throttle_norm * self.max_accel_mph2
        else:
            accel = throttle_norm * self.max_brake_mph2
        return np.array([steering, accel / self.max_accel_mph2],
                        dtype=np.float32)

    def step(self, action):
        """Inject braking directly into the sim, bypassing base throttle mapping."""
        steering_norm = float(action[0])
        throttle_norm = float(action[1])
        max_steering_rad = np.pi / 4

        if throttle_norm >= 0:
            accel_mph2 = throttle_norm * self.max_accel_mph2
        else:
            accel_mph2 = throttle_norm * self.max_brake_mph2

        steering_rad = steering_norm * max_steering_rad

        base_env = self.env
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
# EXTENDED SENSOR + NORMALISED OBS
# ===========================================================================

class ExtendedSensorEnv(gym.ObservationWrapper):
    """300ft sensors, normalised to [0,1], speed appended -> 13D obs."""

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

class ExpFEnv(gym.Wrapper):
    """Full env: CarlosGymEnv -> Braking -> ExtSensor -> SPS + curriculum."""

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

        for sensor in base_env.sensor_array.sensors:
            sensor.sensor_length = SENSOR_LENGTH_FT

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        base_env.current_step = 0
        spd = self._sample_speed()
        base_env.sim.sim_random_reset(speed_range=[spd, spd + 0.01])

        obs_raw = base_env._get_observation()
        norm_sensors = np.array(obs_raw, dtype=np.float32) / SENSOR_LENGTH_FT
        speed_norm = float(np.clip(base_env.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0))
        return np.append(norm_sensors, speed_norm).astype(np.float32), {}


# ===========================================================================
# STAGED TRAINING
# ===========================================================================

def make_env(stage: int) -> ExpFEnv:
    if stage == 1:
        return ExpFEnv(EASY_LANE, EASY_OBS, EASY_SPEED)
    elif stage == 2:
        return ExpFEnv(MED_LANE, MED_OBS, MED_SPEED)
    else:
        return ExpFEnv(HARD_LANE, HARD_OBS, HARD_SPEED_FULL,
                       oversample_frac=HARD_OVERSAMPLE_FRAC,
                       oversample_range=HARD_SPEED_CEIL)


def main():
    print("=" * 70)
    print("ExpF: LSTM (RecurrentPPO) + Extended Sensors + Braking")
    print("=" * 70)
    print(f"  Policy         : MlpLstmPolicy (LSTM hidden=128)")
    print(f"  Sensor length  : {SENSOR_LENGTH_FT} ft  (was 120 ft)")
    print(f"  Observation    : 13D  [0,1] (normalised sensors + speed)")
    print(f"  Action space   : steering [-1,1], throttle [-1,1] (BRAKING)")
    print(f"  SPS ref speed  : {SPS_REFERENCE_SPEED} mph")
    print(f"  Max episode    : {MAX_EPISODE_STEPS} steps")
    print(f"  Stage 1: {STAGE1_STEPS:,} steps  lane={EASY_LANE}  obs={EASY_OBS}")
    print(f"  Stage 2: {STAGE2_STEPS:,} steps  lane={MED_LANE}  obs={MED_OBS}")
    print(f"  Stage 3: {STAGE3_STEPS:,} steps  full pool")
    print("=" * 70)

    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    tb_dir = os.path.join(ROOT_DIR, "expf_lstm_tensorboard")
    os.makedirs(tb_dir, exist_ok=True)

    # -- Stage 1 --
    print(f"\n-- Stage 1: Easy ({STAGE1_STEPS:,} steps) --")
    env1 = make_env(1)
    print(f"  obs={env1.observation_space}  act={env1.action_space}")

    model = RecurrentPPO(
        "MlpLstmPolicy", env1, verbose=1,
        tensorboard_log=tb_dir,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(
            net_arch=[128],           # MLP feature extractor
            lstm_hidden_size=128,     # LSTM hidden state size
            n_lstm_layers=1,
        ),
    )

    cb1 = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ, save_path=models_dir,
        name_prefix=f"{MODEL_SAVE_NAME}_s1", verbose=1,
    )
    model.learn(total_timesteps=STAGE1_STEPS, callback=cb1,
                reset_num_timesteps=True, tb_log_name="expf_lstm_s1")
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
                reset_num_timesteps=False, tb_log_name="expf_lstm_s2")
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
                reset_num_timesteps=False, tb_log_name="expf_lstm_s3")
    final_path = os.path.join(models_dir, f"{MODEL_SAVE_NAME}_final.zip")
    model.save(final_path)
    print(f"\nTraining complete. Final model: {final_path}")

    # -- Verify --
    print("\n-- Verify --")
    env_test = make_env(3)
    obs, _ = env_test.reset()
    print(f"  Obs shape: {obs.shape}")
    print(f"  Obs min={obs.min():.3f}  max={obs.max():.3f}")

    lstm_states = None
    episode_start = np.ones((1,), dtype=bool)
    action, lstm_states = model.predict(
        obs, state=lstm_states, episode_start=episode_start, deterministic=True
    )
    print(f"  Action: {action.round(3)}")
    print(f"  LSTM state shapes: pi={lstm_states[0].shape}, vf={lstm_states[1].shape}")


if __name__ == "__main__":
    main()
