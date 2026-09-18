"""
train_expi_scaled.py — Larger network + LSTM revisit.

Two variants trained from scratch (can't resize checkpoint weights):

PPO (--arch ppo):
  - 256x256 MLP (was 128x128)
  - Same proven curriculum from ExpG/H
  - 2M total steps

LSTM (--arch lstm):
  - 256 LSTM hidden (was 128), 2 layers (was 1)
  - Slower curriculum ramp to prevent collapse
  - Lower learning rate, larger batch for sequence stability
  - n_steps=4096 for longer rollouts (LSTM needs context)
  - 2M total steps

Both use the same env stack (correct fps² units, no-stop-death, speed reward).

Usage:
  python -m rlagent.train_expi_scaled --arch ppo
  python -m rlagent.train_expi_scaled --arch lstm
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
MAX_ACCEL_FPS2      = 11.0
MAX_BRAKE_FPS2      = 15.0
FPS2_TO_MPH2        = (3600**2) / 5280
MAX_EPISODE_STEPS   = 600
CHECKPOINT_FREQ     = 50_000
SPEED_REWARD_COEFF  = 0.8

# 8-stage curriculum — gentler ramp for LSTM stability
STAGES = [
    {   # Stage 1: basic steering
        'name': 'S1_Crawl',
        'steps': 150_000,
        'lanes': [14],
        'obstacles': [4],
        'speed_range': (10.0, 20.0),
        'oversample_frac': 0.0,
        'oversample_range': None,
    },
    {   # Stage 2: gentle speed increase
        'name': 'S2_Walk',
        'steps': 150_000,
        'lanes': [14],
        'obstacles': [4],
        'speed_range': (10.0, 30.0),
        'oversample_frac': 0.0,
        'oversample_range': None,
    },
    {   # Stage 3: moderate speed
        'name': 'S3_Jog',
        'steps': 200_000,
        'lanes': [14, 12],
        'obstacles': [4, 6],
        'speed_range': (10.0, 40.0),
        'oversample_frac': 0.5,
        'oversample_range': (20.0, 40.0),
    },
    {   # Stage 4: medium speed + harder geometry
        'name': 'S4_Run',
        'steps': 250_000,
        'lanes': [14, 12, 11],
        'obstacles': [4, 6, 8],
        'speed_range': (10.0, 50.0),
        'oversample_frac': 0.6,
        'oversample_range': (30.0, 50.0),
    },
    {   # Stage 5: push into boundary zone
        'name': 'S5_Sprint',
        'steps': 300_000,
        'lanes': [14, 12, 11, 10],
        'obstacles': [4, 6, 8],
        'speed_range': (10.0, 60.0),
        'oversample_frac': 0.7,
        'oversample_range': (35.0, 60.0),
    },
    {   # Stage 6: high speed focus
        'name': 'S6_HighGear',
        'steps': 300_000,
        'lanes': [14, 12, 11, 10],
        'obstacles': [4, 6, 8, 10],
        'speed_range': (10.0, 65.0),
        'oversample_frac': 0.75,
        'oversample_range': (40.0, 65.0),
    },
    {   # Stage 7: near-max
        'name': 'S7_Redline',
        'steps': 300_000,
        'lanes': [14, 12, 11, 10],
        'obstacles': [4, 6, 8, 10],
        'speed_range': (10.0, 75.0),
        'oversample_frac': 0.80,
        'oversample_range': (40.0, 70.0),
    },
    {   # Stage 8: final polish with full range
        'name': 'S8_Full',
        'steps': 350_000,
        'lanes': [14, 12, 11, 10],
        'obstacles': [4, 6, 8, 10],
        'speed_range': (10.0, 75.0),
        'oversample_frac': 0.80,
        'oversample_range': (45.0, 75.0),
    },
]

REWARD_POOL = [
    {'in_lane': 1.0, 'in_motion': 0.5,  'collision': -10.0, 'out_lane':  -5.0},
    {'in_lane': 1.0, 'in_motion': 1.0,  'collision':  -5.0, 'out_lane':  -2.0},
    {'in_lane': 2.0, 'in_motion': 0.3,  'collision': -50.0, 'out_lane': -20.0},
]


# ===========================================================================
# WRAPPERS (identical to ExpG/H)
# ===========================================================================

class ImprovedActionWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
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
        throttle_norm = float(action[1])
        max_steering_rad = np.pi / 4

        if throttle_norm >= 0:
            target_fps2 = throttle_norm * MAX_ACCEL_FPS2
        else:
            target_fps2 = throttle_norm * MAX_BRAKE_FPS2

        accel_mph2 = target_fps2 * FPS2_TO_MPH2
        steering_rad = steering_norm * max_steering_rad

        base_env = self._get_base_env()
        base_env.current_step += 1
        active_rw = base_env._reward_weights

        reward = base_env.sim.sim_step_rl(
            external_action=(steering_rad, accel_mph2),
            reward_weights=active_rw,
        )
        obs = base_env._get_observation()

        _, in_lane, in_motion = base_env.sim.get_sim_status()
        collision = getattr(base_env.sim, '_collision', False)

        terminated = collision or not in_lane
        truncated = (base_env.current_step >= base_env.max_steps) and not terminated

        speed_bonus = SPEED_REWARD_COEFF * (
            base_env.vehicle.speed_mph / MAX_SPEED_MPH
        )
        reward += speed_bonus

        info = {
            'in_lane': in_lane,
            'in_motion': in_motion,
            'collision': collision,
            'speed_mph': base_env.vehicle.speed_mph,
        }
        return obs, reward, terminated, truncated, info


class ExtendedSensorEnv(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self._patch_sensors(env)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(13,), dtype=np.float32
        )

    def _patch_sensors(self, env):
        base = env
        while hasattr(base, 'env'):
            base = base.env
        for sensor in base.sensor_array.sensors:
            sensor.sensor_length = SENSOR_LENGTH_FT

    def observation(self, obs_raw):
        norm_sensors = np.array(obs_raw, dtype=np.float32) / SENSOR_LENGTH_FT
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


class ExpIEnv(gym.Wrapper):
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
        ext = ExtendedSensorEnv(improved)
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
    if arch == 'lstm':
        from sb3_contrib import RecurrentPPO
        model_prefix = "rppo_expi_lstm"
        AlgoClass = RecurrentPPO
        policy_name = "MlpLstmPolicy"
        policy_kwargs = dict(
            net_arch=[256],           # larger MLP feature extractor
            lstm_hidden_size=256,     # 2x previous
            n_lstm_layers=2,          # 2 layers (was 1)
        )
        # LSTM-specific hyperparams for stability
        n_steps = 4096              # longer rollouts for temporal context
        batch_size = 128            # larger batch for sequence stability
        learning_rate = 1e-4        # lower LR to prevent collapse
        ent_coef = 0.02             # higher entropy for exploration
    else:
        model_prefix = "ppo_expi"
        AlgoClass = PPO
        policy_name = "MlpPolicy"
        policy_kwargs = dict(net_arch=[256, 256])  # 2x previous
        n_steps = 2048
        batch_size = 64
        learning_rate = 3e-4
        ent_coef = 0.01

    total_steps = sum(s['steps'] for s in STAGES)
    print("=" * 70)
    print(f"ExpI Scaled: {arch.upper()} | 8-Stage Curriculum | {total_steps:,} steps")
    print("=" * 70)
    print(f"  Architecture   : {policy_name}")
    print(f"  Network        : {policy_kwargs}")
    print(f"  n_steps        : {n_steps}")
    print(f"  batch_size     : {batch_size}")
    print(f"  learning_rate  : {learning_rate}")
    print(f"  ent_coef       : {ent_coef}")
    print(f"  Speed reward   : {SPEED_REWARD_COEFF}")
    print(f"  Max episode    : {MAX_EPISODE_STEPS} steps")
    for s in STAGES:
        print(f"  {s['name']}: {s['steps']:>7,} steps  "
              f"lanes={s['lanes']}  obs={s['obstacles']}  "
              f"speed={s['speed_range']}")
    print("=" * 70)

    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    tb_dir = os.path.join(ROOT_DIR, f"expi_{arch}_tensorboard")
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

        env = ExpIEnv(stage_config)

        if model is None:
            model = AlgoClass(
                policy_name, env, verbose=1,
                tensorboard_log=tb_dir,
                learning_rate=learning_rate,
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=ent_coef,
                policy_kwargs=policy_kwargs,
            )
        else:
            model.set_env(env)

        # Decay entropy for LSTM in later stages
        if arch == 'lstm' and stage_idx >= 5:
            model.ent_coef = max(0.005, ent_coef * (0.7 ** (stage_idx - 4)))

        cb = CheckpointCallback(
            save_freq=CHECKPOINT_FREQ, save_path=models_dir,
            name_prefix=f"{model_prefix}_s{stage_idx+1}", verbose=1,
        )
        model.learn(
            total_timesteps=stage_steps, callback=cb,
            reset_num_timesteps=(stage_idx == 0),
            tb_log_name=f"expi_{arch}_{stage_name}",
        )

        stage_path = os.path.join(models_dir, f"{model_prefix}_{stage_name}.zip")
        model.save(stage_path)
        print(f"  Saved: {stage_path}")

    final_path = os.path.join(models_dir, f"{model_prefix}_final.zip")
    model.save(final_path)
    print(f"\nTraining complete. Final model: {final_path}")

    # Quick eval
    print("\n-- Quick eval (20 episodes, deterministic) --")
    env_test = ExpIEnv(STAGES[-1])
    ep_lengths = []
    ep_rewards = []
    max_speeds = []
    terminal_events = {'truncated': 0, 'collision': 0, 'lane_violation': 0}

    lstm_states = None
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
