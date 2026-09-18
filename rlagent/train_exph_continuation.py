"""
train_exph_continuation.py — Continue training from ExpG checkpoint.

Loads the ppo_expg_final.zip checkpoint and trains for another 1.5M steps
with a curriculum focused on the boundary region discovered by SEMBAS:
  - Boundary is around 30-48 mph depending on scenario difficulty
  - Agent already handles low speeds well
  - Need to push high-speed performance up

Strategy:
  Stage 7:  500k steps, 30-55 mph heavily oversampled, medium geometry
  Stage 8:  500k steps, 35-65 mph heavily oversampled, full geometry
  Stage 9:  500k steps, 10-75 mph full range, 80% oversample [40,70]

Key changes from ExpG:
  - Higher speed reward coefficient (0.8 vs 0.5) to incentivise speed
  - Reduced learning rate (1e-4) for fine-tuning stability
  - Longer episodes (600 steps) to give more time for high-speed manoeuvres
  - Increased entropy coefficient early to explore new high-speed strategies

Usage:
  python -m rlagent.train_exph_continuation
"""

import os
import sys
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
# CONFIG — must match ExpG exactly for wrapper compatibility
# ===========================================================================

SENSOR_LENGTH_FT    = 300.0
MAX_SPEED_MPH       = 75.0
SPS_REFERENCE_SPEED = 15.0
MAX_ACCEL_FPS2      = 11.0
MAX_BRAKE_FPS2      = 15.0
FPS2_TO_MPH2        = (3600**2) / 5280
MAX_EPISODE_STEPS   = 600       # longer episodes for high-speed runs
CHECKPOINT_FREQ     = 50_000

# Higher speed reward to push boundary up
SPEED_REWARD_COEFF  = 0.8

# Continuation stages: focused on the boundary region
STAGES = [
    {   # Stage 7: drill the current boundary zone (30-55 mph)
        'name': 'Stage7_BoundaryDrill',
        'steps': 500_000,
        'lanes': [14, 12, 11],
        'obstacles': [4, 6, 8],
        'speed_range': (10.0, 55.0),
        'oversample_frac': 0.80,
        'oversample_range': (30.0, 55.0),
        'lr': 1e-4,
        'ent_coef': 0.02,
    },
    {   # Stage 8: push into 35-65 mph with full geometry
        'name': 'Stage8_HighSpeed',
        'steps': 500_000,
        'lanes': [14, 12, 11, 10],
        'obstacles': [4, 6, 8, 10],
        'speed_range': (10.0, 65.0),
        'oversample_frac': 0.75,
        'oversample_range': (35.0, 65.0),
        'lr': 5e-5,
        'ent_coef': 0.01,
    },
    {   # Stage 9: full range with heavy high-speed bias
        'name': 'Stage9_FullPush',
        'steps': 500_000,
        'lanes': [14, 12, 11, 10],
        'obstacles': [4, 6, 8, 10],
        'speed_range': (10.0, 75.0),
        'oversample_frac': 0.80,
        'oversample_range': (40.0, 70.0),
        'lr': 3e-5,
        'ent_coef': 0.005,
    },
]

REWARD_POOL = [
    {'in_lane': 1.0, 'in_motion': 0.5,  'collision': -10.0, 'out_lane':  -5.0},
    {'in_lane': 1.0, 'in_motion': 1.0,  'collision':  -5.0, 'out_lane':  -2.0},
    {'in_lane': 2.0, 'in_motion': 0.3,  'collision': -50.0, 'out_lane': -20.0},
]


# ===========================================================================
# WRAPPERS — identical to ExpG (required for checkpoint compatibility)
# ===========================================================================

class ImprovedActionWrapper(gym.Wrapper):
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
        throttle_norm = float(action[1])
        max_steering_rad = np.pi / 4

        if throttle_norm >= 0:
            target_fps2 = throttle_norm * self.max_accel_fps2
        else:
            target_fps2 = throttle_norm * self.max_brake_fps2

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
        vehicle_pos = (base_env.vehicle.center_point.x,
                       base_env.vehicle.center_point.y)
        safety_margin = base_env.calculate_safety_margin(vehicle_pos, in_lane)

        terminated = collision or not in_lane
        truncated = (base_env.current_step >= base_env.max_steps) and not terminated

        speed_bonus = self.speed_reward_coeff * (
            base_env.vehicle.speed_mph / MAX_SPEED_MPH
        )
        reward += speed_bonus

        info = {
            'in_lane': in_lane,
            'in_motion': in_motion,
            'collision': collision,
            'position': vehicle_pos,
            'safety_margin': safety_margin,
            'speed_mph': base_env.vehicle.speed_mph,
        }
        return obs, reward, terminated, truncated, info


class ExtendedSensorEnv(gym.ObservationWrapper):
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


class ExpHEnv(gym.Wrapper):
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
# CONTINUATION TRAINING
# ===========================================================================

def main():
    checkpoint = os.path.join(ROOT_DIR, "models", "ppo_expg_final.zip")
    if not os.path.exists(checkpoint):
        print(f"ERROR: Checkpoint not found: {checkpoint}")
        sys.exit(1)

    total_steps = sum(s['steps'] for s in STAGES)
    print("=" * 70)
    print(f"ExpH: Continuation Training from ExpG | {total_steps:,} more steps")
    print("=" * 70)
    print(f"  Checkpoint     : {checkpoint}")
    print(f"  Speed reward   : {SPEED_REWARD_COEFF} (was 0.5)")
    print(f"  Max episode    : {MAX_EPISODE_STEPS} steps (was 400)")
    for s in STAGES:
        print(f"  {s['name']}: {s['steps']:>7,} steps  "
              f"lanes={s['lanes']}  obs={s['obstacles']}  "
              f"speed={s['speed_range']}  "
              f"oversample={s['oversample_frac']*100:.0f}% {s['oversample_range']}")
    print("=" * 70)

    models_dir = os.path.join(ROOT_DIR, "models")
    tb_dir = os.path.join(ROOT_DIR, "exph_tensorboard")
    os.makedirs(tb_dir, exist_ok=True)

    # Load the first stage env for model loading
    env0 = ExpHEnv(STAGES[0])
    model = PPO.load(checkpoint, env=env0)
    print(f"Loaded checkpoint: {checkpoint}")

    for stage_idx, stage_config in enumerate(STAGES):
        stage_name = stage_config['name']
        stage_steps = stage_config['steps']

        print(f"\n{'='*50}")
        print(f"  {stage_name} ({stage_steps:,} steps)")
        print(f"  Speed: {stage_config['speed_range']}  "
              f"oversample {stage_config['oversample_frac']*100:.0f}% "
              f"{stage_config['oversample_range']}")
        print(f"  LR: {stage_config['lr']}  ent_coef: {stage_config['ent_coef']}")
        print(f"{'='*50}")

        env = ExpHEnv(stage_config)
        model.set_env(env)

        # Update hyperparameters for this stage
        model.learning_rate = stage_config['lr']
        model.ent_coef = stage_config['ent_coef']

        cb = CheckpointCallback(
            save_freq=CHECKPOINT_FREQ, save_path=models_dir,
            name_prefix=f"ppo_exph_s{stage_idx+7}", verbose=1,
        )
        model.learn(
            total_timesteps=stage_steps, callback=cb,
            reset_num_timesteps=(stage_idx == 0),
            tb_log_name=f"exph_{stage_name}",
        )

        stage_path = os.path.join(models_dir, f"ppo_exph_{stage_name}.zip")
        model.save(stage_path)
        print(f"  Saved: {stage_path}")

    final_path = os.path.join(models_dir, "ppo_exph_final.zip")
    model.save(final_path)
    print(f"\nTraining complete. Final model: {final_path}")

    # Quick eval
    print("\n-- Quick eval (20 episodes, deterministic) --")
    env_test = ExpHEnv(STAGES[-1])
    ep_lengths = []
    ep_rewards = []
    max_speeds = []
    terminal_events = {'truncated': 0, 'collision': 0, 'lane_violation': 0}

    for ep in range(20):
        obs, _ = env_test.reset()
        total_reward = 0
        max_speed = 0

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
