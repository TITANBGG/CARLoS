"""
train_expg_revised.py — Revised training with curriculum and reward fixes.

FIXES FROM ExpE/ExpF FAILURES
------------------------------
1. STOPPED TERMINATION REMOVED: Agent can brake to 0 mph without dying.
   This lets it explore braking freely. The in_motion reward bonus still
   incentivizes staying in motion, but stopping isn't a death sentence.

2. SPEED REWARD ADDED: Per-step bonus proportional to speed/max_speed.
   Incentivizes going fast, not just surviving. Without this, the optimal
   policy is "go as slow as possible" which defeats the purpose.

3. GRADUAL 6-STAGE CURRICULUM: Smooth speed ramp instead of 3 abrupt jumps.
   Stage 1:  10-20  mph, easy      (100k) — basic steering
   Stage 2:  10-35  mph, easy      (100k) — moderate speed
   Stage 3:  10-45  mph, medium    (150k) — lane variety
   Stage 4:  10-55  mph, medium+   (200k) — harder conditions
   Stage 5:  10-65  mph, hard      (200k) — near-full difficulty
   Stage 6:  10-75  mph, hard+bias (250k) — full difficulty
   Total: 1M steps

4. BRAKING ENABLED: throttle [-1, 1] (same as ExpE/F).

5. EXTENDED SENSORS: 300 ft, normalised [0,1], speed appended (13D).

This script trains BOTH a feedforward PPO and LSTM RecurrentPPO using
the same env, so we can directly compare architectures.

Usage:
  python -m rlagent.train_expg_revised --arch ppo
  python -m rlagent.train_expg_revised --arch lstm
"""

import os
import sys
import argparse
import random

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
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

# Vehicle dynamics limits (in fps²) — must match vehicle.py
MAX_ACCEL_FPS2      = 11.0    # = mph_to_fps(60) / 8.0  (0-60 in 8 sec)
MAX_BRAKE_FPS2      = 15.0    # vehicle.max_breaking_fps2

# BUG FIX: The original carlos_gym_env.py used max_acceleration_mph2 = 20,
# which converts to 0.008 fps² via the broken mph2_to_fps2 factor.
# The vehicle's actual max is 11 fps². So the original throttle was a NO-OP
# (0.07% of actual capacity). We now compute acceleration in fps² directly
# and convert to the "mph2" unit the vehicle interface expects.
FPS2_TO_MPH2 = (3600**2) / 5280  # ≈ 2454.545
MAX_EPISODE_STEPS   = 400
CHECKPOINT_FREQ     = 50_000

# Speed reward coefficient: at 75 mph gives +SPEED_REWARD_COEFF per step
SPEED_REWARD_COEFF  = 0.5

# 6-stage curriculum
STAGES = [
    {   # Stage 1: basic steering at low speed
        'name': 'Stage1_Easy',
        'steps': 100_000,
        'lanes': [14],
        'obstacles': [4],
        'speed_range': (10.0, 20.0),
        'oversample_frac': 0.0,
        'oversample_range': None,
    },
    {   # Stage 2: moderate speed, still easy geometry
        'name': 'Stage2_ModSpeed',
        'steps': 100_000,
        'lanes': [14],
        'obstacles': [4],
        'speed_range': (10.0, 35.0),
        'oversample_frac': 0.0,
        'oversample_range': None,
    },
    {   # Stage 3: introduce lane variety + more obstacles
        'name': 'Stage3_MedGeom',
        'steps': 150_000,
        'lanes': [14, 12],
        'obstacles': [4, 6],
        'speed_range': (10.0, 45.0),
        'oversample_frac': 0.0,
        'oversample_range': None,
    },
    {   # Stage 4: harder geometry, higher speed
        'name': 'Stage4_HardGeom',
        'steps': 200_000,
        'lanes': [14, 12, 11],
        'obstacles': [4, 6, 8],
        'speed_range': (10.0, 55.0),
        'oversample_frac': 0.5,
        'oversample_range': (30.0, 55.0),
    },
    {   # Stage 5: near-full difficulty
        'name': 'Stage5_NearFull',
        'steps': 200_000,
        'lanes': [14, 12, 11, 10],
        'obstacles': [4, 6, 8, 10],
        'speed_range': (10.0, 65.0),
        'oversample_frac': 0.6,
        'oversample_range': (35.0, 65.0),
    },
    {   # Stage 6: full difficulty with high-speed bias
        'name': 'Stage6_Full',
        'steps': 250_000,
        'lanes': [14, 12, 11, 10],
        'obstacles': [4, 6, 8, 10],
        'speed_range': (10.0, 75.0),
        'oversample_frac': 0.70,
        'oversample_range': (30.0, 65.0),
    },
]

REWARD_POOL = [
    {'in_lane': 1.0, 'in_motion': 0.5,  'collision': -10.0, 'out_lane':  -5.0},
    {'in_lane': 1.0, 'in_motion': 1.0,  'collision':  -5.0, 'out_lane':  -2.0},
    {'in_lane': 2.0, 'in_motion': 0.3,  'collision': -50.0, 'out_lane': -20.0},
]


# ===========================================================================
# BRAKING + NO-STOP-DEATH + SPEED REWARD WRAPPER
# ===========================================================================

class ImprovedActionWrapper(gym.Wrapper):
    """
    Combined wrapper that:
    1. Enables braking (throttle [-1, 1])
    2. Removes stopped termination (agent can brake to 0 safely)
    3. Adds speed bonus to reward
    """

    def __init__(self, env, max_accel_fps2=MAX_ACCEL_FPS2,
                 max_brake_fps2=MAX_BRAKE_FPS2,
                 speed_reward_coeff=SPEED_REWARD_COEFF):
        super().__init__(env)
        self.max_accel_fps2 = max_accel_fps2
        self.max_brake_fps2 = max_brake_fps2
        self.speed_reward_coeff = speed_reward_coeff
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
        )

    def _get_base_env(self):
        env = self.env
        while hasattr(env, 'env') and not isinstance(env, CarlosGymEnv):
            env = env.env
        return env

    def step(self, action):
        steering_norm = float(action[0])
        throttle_norm = float(action[1])  # in [-1, 1]
        max_steering_rad = np.pi / 4

        # Map throttle to actual fps² then convert to the "mph2" unit
        # the vehicle interface expects. This fixes the original no-op bug.
        if throttle_norm >= 0:
            target_fps2 = throttle_norm * self.max_accel_fps2
        else:
            target_fps2 = throttle_norm * self.max_brake_fps2

        # Convert fps² to vehicle's "mph2" parameter
        accel_mph2 = target_fps2 * FPS2_TO_MPH2

        steering_rad = steering_norm * max_steering_rad

        base_env = self._get_base_env()
        base_env.current_step += 1

        active_rw = base_env._reward_weights

        # Step the simulator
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

        # FIX: Do NOT terminate on stop. Only terminate on collision or lane exit.
        terminated = collision or not in_lane
        truncated = (base_env.current_step >= base_env.max_steps) and not terminated

        # FIX: Add speed reward bonus
        speed_bonus = self.speed_reward_coeff * (
            base_env.vehicle.speed_mph / MAX_SPEED_MPH
        )
        reward += speed_bonus

        if truncated:
            terminal_event = 'truncated'
        elif collision:
            terminal_event = 'collision'
        elif not in_lane:
            terminal_event = 'lane_violation'
        else:
            terminal_event = None

        info = {
            'in_lane': in_lane,
            'in_motion': in_motion,
            'collision': collision,
            'position': vehicle_pos,
            'safety_margin': safety_margin,
            'terminal_event': terminal_event,
            'speed_mph': base_env.vehicle.speed_mph,
        }
        return obs, reward, terminated, truncated, info


# ===========================================================================
# EXTENDED SENSOR + NORMALISED OBS
# ===========================================================================

class ExtendedSensorEnv(gym.ObservationWrapper):
    """300ft sensors, normalised [0,1], speed appended -> 13D."""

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
        speed_norm = float(np.clip(
            base.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0
        ))
        return np.append(norm_sensors, speed_norm).astype(np.float32)

    def reset(self, seed=None, options=None):
        self._patch_sensors(self.env)
        obs_raw, info = self.env.reset(seed=seed, options=options)
        return self.observation(obs_raw), info


# ===========================================================================
# FULL EXPERIMENT ENV
# ===========================================================================

class ExpGEnv(gym.Wrapper):
    """Full env with curriculum config, braking, extended sensors, SPS."""

    def __init__(self, stage_config, max_steps=MAX_EPISODE_STEPS):
        self.lane_pool = stage_config['lanes']
        self.obs_pool = stage_config['obstacles']
        self.speed_range = stage_config['speed_range']
        self.oversample_frac = stage_config['oversample_frac']
        self.oversample_range = stage_config['oversample_range']
        self._max_steps = max_steps

        base = CarlosGymEnv(
            lane_width_ft=random.choice(self.lane_pool),
            num_obstacles=random.choice(self.obs_pool),
            reward_weights=random.choice(REWARD_POOL),
        )
        base.max_steps = max_steps
        improved = ImprovedActionWrapper(base)
        ext = ExtendedSensorEnv(improved, sensor_length_ft=SENSOR_LENGTH_FT)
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
        speed_norm = float(np.clip(
            base_env.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0
        ))
        return np.append(norm_sensors, speed_norm).astype(np.float32), {}


# ===========================================================================
# TRAINING
# ===========================================================================

def train(arch='ppo'):
    """Train with 6-stage curriculum. arch = 'ppo' or 'lstm'."""

    if arch == 'lstm':
        from sb3_contrib import RecurrentPPO
        model_prefix = "rppo_expg_lstm"
        AlgoClass = RecurrentPPO
        policy_name = "MlpLstmPolicy"
        policy_kwargs = dict(
            net_arch=[128],
            lstm_hidden_size=128,
            n_lstm_layers=1,
        )
    else:
        model_prefix = "ppo_expg"
        AlgoClass = PPO
        policy_name = "MlpPolicy"
        policy_kwargs = dict(net_arch=[128, 128])

    total_steps = sum(s['steps'] for s in STAGES)
    print("=" * 70)
    print(f"ExpG Revised: {arch.upper()} | 6-Stage Curriculum | {total_steps:,} steps")
    print("=" * 70)
    print(f"  Architecture   : {policy_name}")
    print(f"  Sensor length  : {SENSOR_LENGTH_FT} ft")
    print(f"  Observation    : 13D [0,1] (sensors + speed)")
    print(f"  Action space   : [-1,1] x [-1,1] (steering + throttle/brake)")
    print(f"  Speed reward   : +{SPEED_REWARD_COEFF} * (speed/max_speed) per step")
    print(f"  Stop terminal  : DISABLED (agent can brake to 0 safely)")
    print(f"  Max episode    : {MAX_EPISODE_STEPS} steps")
    for i, s in enumerate(STAGES):
        print(f"  {s['name']}: {s['steps']:>7,} steps  "
              f"lanes={s['lanes']}  obs={s['obstacles']}  "
              f"speed={s['speed_range']}")
    print("=" * 70)

    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    tb_dir = os.path.join(ROOT_DIR, f"expg_{arch}_tensorboard")
    os.makedirs(tb_dir, exist_ok=True)

    model = None

    for stage_idx, stage_config in enumerate(STAGES):
        stage_name = stage_config['name']
        stage_steps = stage_config['steps']
        print(f"\n{'='*50}")
        print(f"  {stage_name} ({stage_steps:,} steps)")
        print(f"  Speed: {stage_config['speed_range']}")
        if stage_config['oversample_frac'] > 0:
            print(f"  Oversample: {stage_config['oversample_frac']*100:.0f}% "
                  f"in {stage_config['oversample_range']}")
        print(f"{'='*50}")

        env = ExpGEnv(stage_config)

        if model is None:
            # First stage: create model
            model = AlgoClass(
                policy_name, env, verbose=1,
                tensorboard_log=tb_dir,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                policy_kwargs=policy_kwargs,
            )
        else:
            model.set_env(env)

        cb = CheckpointCallback(
            save_freq=CHECKPOINT_FREQ, save_path=models_dir,
            name_prefix=f"{model_prefix}_s{stage_idx+1}", verbose=1,
        )
        model.learn(
            total_timesteps=stage_steps, callback=cb,
            reset_num_timesteps=(stage_idx == 0),
            tb_log_name=f"expg_{arch}_{stage_name}",
        )

        stage_path = os.path.join(
            models_dir, f"{model_prefix}_{stage_name}.zip"
        )
        model.save(stage_path)
        print(f"  Saved: {stage_path}")

    # Final save
    final_path = os.path.join(models_dir, f"{model_prefix}_final.zip")
    model.save(final_path)
    print(f"\nTraining complete. Final model: {final_path}")

    # Verify
    print("\n-- Verify --")
    env_test = ExpGEnv(STAGES[-1])
    obs, _ = env_test.reset()
    print(f"  Obs shape: {obs.shape}  range: [{obs.min():.3f}, {obs.max():.3f}]")

    if arch == 'lstm':
        lstm_states = None
        episode_start = np.ones((1,), dtype=bool)
        action, lstm_states = model.predict(
            obs, state=lstm_states, episode_start=episode_start, deterministic=True
        )
        print(f"  Action: {action.round(3)}")
    else:
        action, _ = model.predict(obs, deterministic=True)
        print(f"  Action: {action.round(3)}")

    # Quick eval: run 20 episodes and report stats
    print("\n-- Quick eval (20 episodes, deterministic) --")
    ep_lengths = []
    ep_rewards = []
    max_speeds = []
    terminal_events = {'truncated': 0, 'collision': 0, 'lane_violation': 0}

    lstm_states = None if arch == 'lstm' else None
    episode_start = np.ones((1,), dtype=bool) if arch == 'lstm' else None

    for ep in range(20):
        obs, _ = env_test.reset()
        total_reward = 0
        max_speed = 0
        if arch == 'lstm':
            lstm_states = None
            episode_start = np.ones((1,), dtype=bool)

        for step in range(MAX_EPISODE_STEPS):
            if arch == 'lstm':
                action, lstm_states = model.predict(
                    obs, state=lstm_states, episode_start=episode_start,
                    deterministic=True
                )
                episode_start = np.zeros((1,), dtype=bool)
            else:
                action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env_test.step(action)
            total_reward += reward
            spd = info.get('speed_mph', 0)
            if spd > max_speed:
                max_speed = spd

            if terminated or truncated:
                event = info.get('terminal_event', 'unknown')
                if event in terminal_events:
                    terminal_events[event] += 1
                ep_lengths.append(step + 1)
                ep_rewards.append(total_reward)
                max_speeds.append(max_speed)
                break

    print(f"  Mean ep length : {np.mean(ep_lengths):.1f} / {MAX_EPISODE_STEPS}")
    print(f"  Mean reward    : {np.mean(ep_rewards):.1f}")
    print(f"  Mean max speed : {np.mean(max_speeds):.1f} mph")
    print(f"  Max speed seen : {np.max(max_speeds):.1f} mph")
    print(f"  Terminal events: {terminal_events}")
    print(f"  Survival rate  : "
          f"{terminal_events.get('truncated', 0)/max(len(ep_lengths),1)*100:.0f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', choices=['ppo', 'lstm'], default='ppo')
    args = parser.parse_args()
    train(args.arch)
