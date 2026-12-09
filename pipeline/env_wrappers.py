"""
env_wrappers.py — Canonical wrapper stack for CARLoS RL training and evaluation.

Extracted from the duplicated code across train_expg_revised.py,
train_exph_continuation.py, and run_sembas_scan.py. All training
and evaluation now imports from here.

Wrapper stack (bottom-up):
  CarlosGymEnv → ImprovedActionWrapper → ExtendedSensorEnv
    → SpeedProportionalSteeringEnv → CurriculumEnv
"""

from __future__ import annotations

import os
import sys
import random
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from rlagent.carlos_gym_env import CarlosGymEnv
from rlagent.speed_proportional_steering import SpeedProportionalSteeringEnv

# ---------------------------------------------------------------------------
# Physical constants — must match vehicle.py / original training scripts
# ---------------------------------------------------------------------------

SENSOR_LENGTH_FT: float = 300.0
MAX_SPEED_MPH: float = 75.0
SPS_REFERENCE_SPEED: float = 15.0

# Vehicle dynamics limits (in fps²)
MAX_ACCEL_FPS2: float = 11.0   # 0-60 in 8 sec
MAX_BRAKE_FPS2: float = 15.0   # vehicle.max_breaking_fps2
N_STACK: int = 4               # frame stack depth for framestack mode

# Unit conversion: fps² → the "mph2" unit the vehicle interface expects
FPS2_TO_MPH2: float = (3600**2) / 5280  # ≈ 2454.545

REWARD_POOL: List[Dict[str, float]] = [
    {"in_lane": 1.0, "in_motion": 0.5,  "collision": -10.0, "out_lane":  -5.0},
    {"in_lane": 1.0, "in_motion": 1.0,  "collision":  -5.0, "out_lane":  -2.0},
    {"in_lane": 2.0, "in_motion": 0.3,  "collision": -50.0, "out_lane": -20.0},
]


# ---------------------------------------------------------------------------
# ImprovedActionWrapper — braking, no-stop-death, speed reward
# ---------------------------------------------------------------------------

class ImprovedActionWrapper(gym.Wrapper):
    """
    1. Enables braking: throttle [-1, 1] (not just [0, 1])
    2. Removes stopped termination (agent can brake to 0 safely)
    3. Adds per-step speed bonus to reward
    """

    def __init__(
        self,
        env: gym.Env,
        max_accel_fps2: float = MAX_ACCEL_FPS2,
        max_brake_fps2: float = MAX_BRAKE_FPS2,
        speed_reward_coeff: float = 0.5,
    ):
        super().__init__(env)
        self.max_accel_fps2 = max_accel_fps2
        self.max_brake_fps2 = max_brake_fps2
        self.speed_reward_coeff = speed_reward_coeff
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
        )

    def _get_base_env(self) -> CarlosGymEnv:
        env = self.env
        while hasattr(env, "env") and not isinstance(env, CarlosGymEnv):
            env = env.env
        return env

    def step(self, action):
        steering_norm = float(action[0])
        throttle_norm = float(action[1])  # in [-1, 1]
        max_steering_rad = np.pi / 4

        # Map throttle to actual fps² then convert to "mph2"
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
        collision = getattr(base_env.sim, "_collision", False)
        vehicle_pos = (
            base_env.vehicle.center_point.x,
            base_env.vehicle.center_point.y,
        )
        safety_margin = base_env.calculate_safety_margin(vehicle_pos, in_lane)

        # Only terminate on collision or lane exit — NOT on stop
        terminated = collision or not in_lane
        truncated = (base_env.current_step >= base_env.max_steps) and not terminated

        # Speed reward bonus
        speed_bonus = self.speed_reward_coeff * (
            base_env.vehicle.speed_mph / MAX_SPEED_MPH
        )
        reward += speed_bonus

        if truncated:
            terminal_event = "truncated"
        elif collision:
            terminal_event = "collision"
        elif not in_lane:
            terminal_event = "lane_violation"
        else:
            terminal_event = None

        info = {
            "in_lane": in_lane,
            "in_motion": in_motion,
            "collision": collision,
            "position": vehicle_pos,
            "safety_margin": safety_margin,
            "terminal_event": terminal_event,
            "speed_mph": base_env.vehicle.speed_mph,
        }
        return obs, reward, terminated, truncated, info


# ---------------------------------------------------------------------------
# ExtendedSensorEnv — 300ft sensors, normalised [0,1], speed appended → 13D
# ---------------------------------------------------------------------------

class ExtendedSensorEnv(gym.ObservationWrapper):
    """300ft sensors, normalised [0,1], speed appended → 13D."""

    def __init__(self, env: gym.Env, sensor_length_ft: float = SENSOR_LENGTH_FT):
        super().__init__(env)
        self.sensor_length_ft = sensor_length_ft
        self._patch_sensors(env)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(13,), dtype=np.float32
        )

    def _patch_sensors(self, env: gym.Env) -> None:
        base = env
        while hasattr(base, "env"):
            base = base.env
        for sensor in base.sensor_array.sensors:
            sensor.sensor_length = self.sensor_length_ft

    def observation(self, obs_raw):
        norm_sensors = np.array(obs_raw, dtype=np.float32) / self.sensor_length_ft
        base = self.env
        while hasattr(base, "env"):
            base = base.env
        speed_norm = float(
            np.clip(base.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0)
        )
        return np.append(norm_sensors, speed_norm).astype(np.float32)

    def reset(self, seed=None, options=None):
        self._patch_sensors(self.env)
        obs_raw, info = self.env.reset(seed=seed, options=options)
        return self.observation(obs_raw), info


# ---------------------------------------------------------------------------
# FrameStackWrapper — stacks N frames for temporal information (52D for N=4)
# ---------------------------------------------------------------------------

class FrameStackWrapper(gym.Wrapper):
    """Stack the last N observations to provide temporal context."""

    def __init__(self, env: gym.Env, n_stack: int = N_STACK):
        super().__init__(env)
        self.n_stack = n_stack
        self.frames: deque = deque(maxlen=n_stack)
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


# ---------------------------------------------------------------------------
# CurriculumEnv — parameterised by stage config, resamples on reset
# ---------------------------------------------------------------------------

FULL_LANES = [10, 11, 12, 13, 14]
FULL_OBSTACLES = [4, 5, 6, 7, 8, 9, 10]
FULL_SPEED_RANGE = (10.0, 75.0)


class CurriculumEnv(gym.Wrapper):
    """
    Full curriculum env: wraps CarlosGymEnv with the complete wrapper stack
    and resamples scenario difficulty on each reset.

    Supports three distribution-management features to prevent catastrophic
    forgetting:

    1. **Rehearsal mixing** (rehearsal_frac): a fraction of episodes always
       sample from the full scenario range (all lanes, all obstacles, all
       speeds) so the agent never stops practicing mastered skills.

    2. **Progressive difficulty** (progressive): ramps the fraction of
       hard/boundary episodes from 0% at the start of the stage to
       (1 - rehearsal_frac) at the end, so the value function can
       calibrate from easy configs before being pushed.

    3. **Reduced oversampling**: oversample_frac controls how aggressively
       the hard tier concentrates on the boundary speed range.
    """

    def __init__(
        self,
        lanes: Sequence[int],
        obstacles: Sequence[int],
        speed_range: Tuple[float, float],
        oversample_frac: float = 0.0,
        oversample_range: Optional[Tuple[float, float]] = None,
        max_episode_steps: int = 600,
        speed_reward_coeff: float = 0.5,
        frame_stack: bool = False,
        rehearsal_frac: float = 0.3,
        progressive: bool = True,
        total_stage_steps: int = 0,
    ):
        self.lane_pool = list(lanes)
        self.obs_pool = list(obstacles)
        self.speed_range = speed_range
        self.oversample_frac = oversample_frac
        self.oversample_range = oversample_range
        self._max_steps = max_episode_steps
        self._speed_reward_coeff = speed_reward_coeff
        self._frame_stack = frame_stack
        self.rehearsal_frac = rehearsal_frac
        self.progressive = progressive
        self._total_stage_steps = max(total_stage_steps, 1)
        self._steps_done = 0

        base = CarlosGymEnv(
            lane_width_ft=random.choice(self.lane_pool),
            num_obstacles=random.choice(self.obs_pool),
            reward_weights=random.choice(REWARD_POOL),
        )
        base.max_steps = max_episode_steps
        improved = ImprovedActionWrapper(
            base, speed_reward_coeff=speed_reward_coeff
        )
        ext = ExtendedSensorEnv(improved, sensor_length_ft=SENSOR_LENGTH_FT)
        sps = SpeedProportionalSteeringEnv(
            ext, reference_speed_mph=SPS_REFERENCE_SPEED
        )
        env = sps
        if frame_stack:
            env = FrameStackWrapper(env, n_stack=N_STACK)
        super().__init__(env)

    def step(self, action):
        result = self.env.step(action)
        self._steps_done += 1
        return result

    def _sample_speed(self) -> float:
        if self.oversample_frac > 0 and random.random() < self.oversample_frac:
            lo, hi = self.oversample_range
        else:
            lo, hi = self.speed_range
        return random.uniform(lo, hi)

    def _sample_config(self) -> Tuple[int, int, float]:
        """Three-tier sampling: rehearsal, moderate, hard."""
        progress = min(self._steps_done / self._total_stage_steps, 1.0)
        r = random.random()

        # Tier 1: Rehearsal — full range, no oversampling
        if r < self.rehearsal_frac:
            lw = random.choice(FULL_LANES)
            n_o = random.choice(FULL_OBSTACLES)
            spd = random.uniform(*FULL_SPEED_RANGE)
            return lw, n_o, spd

        # Tier 2 vs 3: progressive ramp from moderate to hard
        if self.progressive:
            hard_prob = progress
            if random.random() > hard_prob:
                # Moderate: full geometry diversity, stage speed range, no oversample
                lw = random.choice(FULL_LANES)
                n_o = random.choice(FULL_OBSTACLES)
                spd = random.uniform(*self.speed_range)
                return lw, n_o, spd

        # Tier 3: Hard — stage's focused distribution with oversampling
        lw = random.choice(self.lane_pool)
        n_o = random.choice(self.obs_pool)
        spd = self._sample_speed()
        return lw, n_o, spd

    def _get_base_env(self) -> CarlosGymEnv:
        env = self.env
        while hasattr(env, "env"):
            env = env.env
        return env

    def reset(self, seed=None, options=None):
        lw, n_o, spd = self._sample_config()
        rw = random.choice(REWARD_POOL)

        base_env = self._get_base_env()
        CarlosGymEnv.__init__(
            base_env, lane_width_ft=lw, num_obstacles=n_o, reward_weights=rw
        )
        base_env.max_steps = self._max_steps

        for sensor in base_env.sensor_array.sensors:
            sensor.sensor_length = SENSOR_LENGTH_FT

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        base_env.current_step = 0
        base_env.sim.sim_random_reset(speed_range=[spd, spd + 0.01])

        obs_raw = base_env._get_observation()
        norm_sensors = np.array(obs_raw, dtype=np.float32) / SENSOR_LENGTH_FT
        speed_norm = float(
            np.clip(base_env.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0)
        )
        single_obs = np.append(norm_sensors, speed_norm).astype(np.float32)

        if self._frame_stack:
            # Find the FrameStackWrapper in the chain and reset its buffer
            env = self.env
            while env is not None:
                if isinstance(env, FrameStackWrapper):
                    env.frames.clear()
                    for _ in range(env.n_stack):
                        env.frames.append(single_obs)
                    return env._get_stacked(), {}
                env = getattr(env, "env", None)

        return single_obs, {}


# ---------------------------------------------------------------------------
# EvalEnv — minimal wrapper for SEMBAS evaluation (no curriculum randomisation)
# ---------------------------------------------------------------------------

class EvalEnv:
    """
    Creates a single-scenario environment for model evaluation.
    Used by the SEMBAS scanner and convergence checker.
    """

    @staticmethod
    def make(
        lane_width_ft: int = 14,
        num_obstacles: int = 4,
        max_episode_steps: int = 600,
        env_seed: Optional[int] = None,
    ) -> gym.Env:
        kwargs = {"lane_width_ft": lane_width_ft, "num_obstacles": num_obstacles}
        if env_seed is not None:
            kwargs["seed"] = env_seed

        base = CarlosGymEnv(**kwargs)
        base.max_steps = max_episode_steps
        braking = ImprovedActionWrapper(base)
        ext = ExtendedSensorEnv(braking)
        sps = SpeedProportionalSteeringEnv(
            ext, reference_speed_mph=SPS_REFERENCE_SPEED
        )
        return sps
