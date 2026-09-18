"""
train_expk_framestack.py — Frame stacking for temporal info without LSTM.

Instead of LSTM (which keeps collapsing), stack the last 4 observations.
This gives the policy implicit velocity/acceleration info via differences
between frames, without recurrent training instability.

  4 frames × 13D obs = 52D input
  128x128 MLP (proven architecture)

The agent can learn:
  - Sensor rate of change (obstacle approaching fast vs slow)
  - Speed trajectory (accelerating vs decelerating)
  - Recent steering history

Usage:
  python -m rlagent.train_expk_framestack
"""

import os
import sys
import random
from collections import deque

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
SPEED_REWARD_COEFF  = 0.5
N_STACK             = 4          # number of frames to stack
OBS_DIM             = 13         # per-frame observation dimension

STAGES = [
    {'name': 'S1_Crawl',    'steps': 150_000, 'lanes': [14],             'obstacles': [4],          'speed_range': (10.0, 20.0), 'oversample_frac': 0.0,  'oversample_range': None},
    {'name': 'S2_Walk',     'steps': 150_000, 'lanes': [14],             'obstacles': [4],          'speed_range': (10.0, 30.0), 'oversample_frac': 0.0,  'oversample_range': None},
    {'name': 'S3_Jog',      'steps': 200_000, 'lanes': [14, 12],        'obstacles': [4, 6],       'speed_range': (10.0, 40.0), 'oversample_frac': 0.5,  'oversample_range': (20.0, 40.0)},
    {'name': 'S4_Run',      'steps': 250_000, 'lanes': [14, 12, 11],    'obstacles': [4, 6, 8],    'speed_range': (10.0, 50.0), 'oversample_frac': 0.6,  'oversample_range': (30.0, 50.0)},
    {'name': 'S5_Sprint',   'steps': 300_000, 'lanes': [14, 12, 11, 10],'obstacles': [4, 6, 8],    'speed_range': (10.0, 60.0), 'oversample_frac': 0.7,  'oversample_range': (35.0, 60.0)},
    {'name': 'S6_HighGear', 'steps': 300_000, 'lanes': [14, 12, 11, 10],'obstacles': [4, 6, 8, 10],'speed_range': (10.0, 65.0), 'oversample_frac': 0.75, 'oversample_range': (40.0, 65.0)},
    {'name': 'S7_Redline',  'steps': 300_000, 'lanes': [14, 12, 11, 10],'obstacles': [4, 6, 8, 10],'speed_range': (10.0, 75.0), 'oversample_frac': 0.80, 'oversample_range': (40.0, 70.0)},
    {'name': 'S8_Full',     'steps': 350_000, 'lanes': [14, 12, 11, 10],'obstacles': [4, 6, 8, 10],'speed_range': (10.0, 75.0), 'oversample_frac': 0.80, 'oversample_range': (45.0, 75.0)},
]

REWARD_POOL = [
    {'in_lane': 1.0, 'in_motion': 0.5,  'collision': -10.0, 'out_lane':  -5.0},
    {'in_lane': 1.0, 'in_motion': 1.0,  'collision':  -5.0, 'out_lane':  -2.0},
    {'in_lane': 2.0, 'in_motion': 0.3,  'collision': -50.0, 'out_lane': -20.0},
]


# ===========================================================================
# WRAPPERS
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
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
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


class FrameStackWrapper(gym.Wrapper):
    """Stack last N observations into a single flat vector."""

    def __init__(self, env, n_stack=N_STACK):
        super().__init__(env)
        self.n_stack = n_stack
        self.frames = deque(maxlen=n_stack)
        low = np.tile(env.observation_space.low, n_stack)
        high = np.tile(env.observation_space.high, n_stack)
        self.observation_space = spaces.Box(
            low=low, high=high, dtype=np.float32
        )

    def _get_stacked(self):
        return np.concatenate(list(self.frames)).astype(np.float32)

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        for _ in range(self.n_stack):
            self.frames.append(obs)
        return self._get_stacked(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_stacked(), reward, terminated, truncated, info


class ExpKEnv(gym.Wrapper):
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
        stacked = FrameStackWrapper(sps, n_stack=N_STACK)
        super().__init__(stacked)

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

        # Build the base observation
        obs_raw = base_env._get_observation()
        norm_sensors = np.array(obs_raw, dtype=np.float32) / SENSOR_LENGTH_FT
        speed_norm = float(np.clip(
            base_env.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0
        ))
        single_obs = np.append(norm_sensors, speed_norm).astype(np.float32)

        # Reset the frame stack with the initial observation
        frame_stack = self.env  # FrameStackWrapper
        while not isinstance(frame_stack, FrameStackWrapper):
            frame_stack = frame_stack.env
        frame_stack.frames.clear()
        for _ in range(N_STACK):
            frame_stack.frames.append(single_obs)

        return frame_stack._get_stacked(), {}


def main():
    total_steps = sum(s['steps'] for s in STAGES)
    print("=" * 70)
    print(f"ExpK: Frame Stacking (4×13D=52D) + PPO 128x128 | {total_steps:,} steps")
    print("=" * 70)
    print(f"  Network        : MlpPolicy [128, 128]")
    print(f"  Frame stack    : {N_STACK} frames × {OBS_DIM}D = {N_STACK * OBS_DIM}D input")
    print(f"  Speed reward   : {SPEED_REWARD_COEFF}")
    print(f"  Max episode    : {MAX_EPISODE_STEPS} steps")
    for s in STAGES:
        print(f"  {s['name']}: {s['steps']:>7,} steps  "
              f"lanes={s['lanes']}  obs={s['obstacles']}  "
              f"speed={s['speed_range']}")
    print("=" * 70)

    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    tb_dir = os.path.join(ROOT_DIR, "expk_tensorboard")
    os.makedirs(tb_dir, exist_ok=True)

    model = None
    for stage_idx, stage_config in enumerate(STAGES):
        stage_name = stage_config['name']
        stage_steps = stage_config['steps']

        print(f"\n{'='*50}")
        print(f"  {stage_name} ({stage_steps:,} steps)")
        print(f"{'='*50}")

        env = ExpKEnv(stage_config)

        if model is None:
            model = PPO(
                "MlpPolicy", env, verbose=1,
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
        else:
            model.set_env(env)

        cb = CheckpointCallback(
            save_freq=CHECKPOINT_FREQ, save_path=models_dir,
            name_prefix=f"ppo_expk_s{stage_idx+1}", verbose=1,
        )
        model.learn(
            total_timesteps=stage_steps, callback=cb,
            reset_num_timesteps=(stage_idx == 0),
            tb_log_name=f"expk_{stage_name}",
        )
        stage_path = os.path.join(models_dir, f"ppo_expk_{stage_name}.zip")
        model.save(stage_path)
        print(f"  Saved: {stage_path}")

    final_path = os.path.join(models_dir, "ppo_expk_final.zip")
    model.save(final_path)
    print(f"\nTraining complete. Final model: {final_path}")

    # Quick eval
    print("\n-- Quick eval (20 episodes, deterministic) --")
    env_test = ExpKEnv(STAGES[-1])
    ep_lengths, ep_rewards, max_speeds = [], [], []
    terminal_events = {'truncated': 0, 'collision': 0, 'lane_violation': 0}

    for ep in range(20):
        obs, _ = env_test.reset()
        total_reward, max_speed = 0, 0
        for step in range(MAX_EPISODE_STEPS):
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
    main()
