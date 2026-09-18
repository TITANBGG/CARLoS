"""
run_expg_sembas_scan.py — SEMBAS boundary scan for ExpG checkpoints.

Self-contained: runs the full 3-phase SEMBAS scan (LHS → bisection → walk)
without needing the socket server/client setup. Uses the same ExpG wrapper
stack (braking with correct fps² units, 300ft sensors, normalised obs, SPS).

Usage:
    python -m rlagent.run_expg_sembas_scan \
        --checkpoint models/ppo_expg_final.zip \
        --output expg_boundary_scan.json
"""

import argparse
import json
import math
import os
import sys
import random

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

os.environ["SDL_VIDEODRIVER"] = "dummy"

from rlagent.carlos_gym_env import CarlosGymEnv
from rlagent.speed_proportional_steering import SpeedProportionalSteeringEnv

# ===========================================================================
# CONFIG — must match train_expg_revised.py
# ===========================================================================

SENSOR_LENGTH_FT    = 300.0
MAX_SPEED_MPH       = 75.0
SPS_REFERENCE_SPEED = 15.0
MAX_ACCEL_FPS2      = 11.0
MAX_BRAKE_FPS2      = 15.0
FPS2_TO_MPH2        = (3600**2) / 5280
MAX_EPISODE_STEPS   = 400

# SEMBAS config
NDIM = 3
INITIAL_SAMPLES = 20
TARGET_BOUNDARY_PTS = 35
BISECTION_MAX_ITERS = 12
BISECTION_TOL = 0.02
WALK_STEP = 0.06
WALK_ATTEMPTS = 3
MASTER_SEED = 42


# ===========================================================================
# ExpG evaluation wrappers (must match training stack exactly)
# ===========================================================================

class BrakingActionWrapper(gym.Wrapper):
    """Maps throttle [-1,1] to actual fps² acceleration via correct unit conversion."""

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

        # Match training: no stop termination
        terminated = collision or not in_lane
        truncated = (base_env.current_step >= base_env.max_steps) and not terminated

        info = {
            'in_lane': in_lane,
            'in_motion': in_motion,
            'collision': collision,
            'speed_mph': base_env.vehicle.speed_mph,
        }
        return obs, reward, terminated, truncated, info


class ExtendedSensorEnv(gym.ObservationWrapper):
    """300ft sensors, normalised [0,1], speed appended -> 13D."""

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


# ===========================================================================
# Scenario evaluator
# ===========================================================================

class ExpGEvaluator:
    """Deterministic evaluator for ExpG PPO checkpoints."""

    def __init__(self, model_path: str, seed: int = MASTER_SEED):
        self.seed = seed

        # Build a representative env for model loading
        base = CarlosGymEnv()
        base.max_steps = MAX_EPISODE_STEPS
        braking = BrakingActionWrapper(base)
        ext = ExtendedSensorEnv(braking)
        sps = SpeedProportionalSteeringEnv(ext, reference_speed_mph=SPS_REFERENCE_SPEED)

        self.model = PPO.load(model_path, env=sps)
        print(f"Model loaded: {model_path}")

    def evaluate_vector(self, x: np.ndarray) -> bool:
        """Evaluate normalised scenario [0,1]^3 -> PASS/FAIL."""
        lane_width = 10.0 + float(x[0]) * 4.0
        num_obstacles = 4.0 + float(x[1]) * 6.0
        speed = 10.0 + float(x[2]) * 65.0
        return self.evaluate(lane_width, num_obstacles, speed)

    def evaluate(self, lane_width_ft, num_obstacles, initial_speed_mph) -> bool:
        lane_width = int(round(lane_width_ft))
        n_obs = int(round(num_obstacles))

        env_seed = (self.seed * 31337 + lane_width * 997 + n_obs * 101) % (2 ** 31)

        base = CarlosGymEnv(
            seed=env_seed,
            lane_width_ft=lane_width,
            num_obstacles=n_obs,
        )
        base.max_steps = MAX_EPISODE_STEPS

        braking = BrakingActionWrapper(base)
        ext = ExtendedSensorEnv(braking)
        sps = SpeedProportionalSteeringEnv(ext, reference_speed_mph=SPS_REFERENCE_SPEED)

        obs, _ = sps.reset(seed=env_seed)

        # Override speed to the requested value
        base.vehicle.speed_fps = base.vehicle.mph_to_fps(
            float(np.clip(initial_speed_mph, 0.1, 150.0))
        )
        # Re-read obs with correct speed
        obs_raw = base._get_observation()
        norm_sensors = np.array(obs_raw, dtype=np.float32) / SENSOR_LENGTH_FT
        speed_norm = float(np.clip(
            base.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0
        ))
        obs = np.append(norm_sensors, speed_norm).astype(np.float32)

        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = sps.step(action)

        sps.close()
        return bool(truncated)


# ===========================================================================
# SEMBAS scan (inline, no sockets)
# ===========================================================================

def clamp01(v): return max(0.0, min(1.0, v))

def latin_hypercube(n, d, seed=0):
    rng = random.Random(seed)
    intervals = [[i / n, (i + 1) / n] for i in range(n)]
    cols = []
    for _ in range(d):
        perm = intervals[:]
        rng.shuffle(perm)
        cols.append([rng.uniform(lo, hi) for lo, hi in perm])
    return [[cols[dim][i] for dim in range(d)] for i in range(n)]


def _log(n, x, label):
    lw = round(10 + x[0] * 4)
    obs = round(4 + x[1] * 6)
    spd = 10.0 + x[2] * 65.0
    print(f"  [{n:>4}] lane={lw}ft  obs={obs}  spd={spd:5.1f}mph  ->  {label}")


class ScanState:
    def __init__(self):
        self.pass_pts = []
        self.fail_pts = []
        self.boundary_pts = []
        self.n_queries = 0


def query(evaluator, state, x):
    result = evaluator.evaluate_vector(np.array(x))
    state.n_queries += 1
    _log(state.n_queries, x, "PASS" if result else "FAIL")
    (state.pass_pts if result else state.fail_pts).append(x)
    return result


def phase1(evaluator, state):
    print(f"=== Phase 1: Latin Hypercube ({INITIAL_SAMPLES} pts) ===")
    low_speed_seeds = [
        [1.0, 0.0, 0.000],
        [0.5, 0.0, 0.010],
        [1.0, 1.0, 0.015],
        [0.0, 0.5, 0.020],
        [0.5, 1.0, 0.030],
    ]
    for x in low_speed_seeds:
        query(evaluator, state, x)
    for x in latin_hypercube(INITIAL_SAMPLES - len(low_speed_seeds), NDIM, seed=0):
        query(evaluator, state, x)
    print(f"  -> {len(state.pass_pts)} pass, {len(state.fail_pts)} fail\n")


def bisect(evaluator, state, p_pass, p_fail):
    lo, hi = list(p_pass), list(p_fail)
    for _ in range(BISECTION_MAX_ITERS):
        mid = [clamp01((lo[i] + hi[i]) / 2) for i in range(NDIM)]
        result = evaluator.evaluate_vector(np.array(mid))
        state.n_queries += 1
        _log(state.n_queries, mid, "PASS" if result else "FAIL")
        if result:
            lo = mid
            state.pass_pts.append(mid)
        else:
            hi = mid
            state.fail_pts.append(mid)
        if math.sqrt(sum((hi[i] - lo[i])**2 for i in range(NDIM))) < BISECTION_TOL:
            break
    bp = [(lo[i] + hi[i]) / 2 for i in range(NDIM)]
    state.boundary_pts.append(bp)
    spd = 10.0 + bp[2] * 65.0
    print(f"    -> boundary #{len(state.boundary_pts)}: speed={spd:.1f}mph  {[f'{v:.3f}' for v in bp]}")
    return bp


def phase2(evaluator, state, max_bdry=20):
    print(f"=== Phase 2: Bisection ===")
    rng = random.Random(1)
    pairs = [(pp, fp) for pp in state.pass_pts for fp in state.fail_pts]
    rng.shuffle(pairs)
    for pp, fp in pairs:
        if len(state.boundary_pts) >= max_bdry:
            break
        bisect(evaluator, state, pp, fp)
    print(f"  -> {len(state.boundary_pts)} boundary pts\n")


def phase3(evaluator, state):
    print(f"=== Phase 3: Boundary Walk (target: {TARGET_BOUNDARY_PTS}) ===")
    rng = random.Random(2)
    seeds = list(state.boundary_pts)
    rng.shuffle(seeds)
    for bp in seeds:
        if len(state.boundary_pts) >= TARGET_BOUNDARY_PTS:
            break
        for _ in range(WALK_ATTEMPTS):
            if len(state.boundary_pts) >= TARGET_BOUNDARY_PTS:
                break
            d = [rng.gauss(0, 1) for _ in range(NDIM)]
            norm = math.sqrt(sum(v**2 for v in d))
            if norm < 1e-9:
                continue
            d = [v / norm for v in d]
            p_plus = [clamp01(bp[i] + d[i] * WALK_STEP) for i in range(NDIM)]
            p_minus = [clamp01(bp[i] - d[i] * WALK_STEP) for i in range(NDIM)]
            r_plus = query(evaluator, state, p_plus)
            r_minus = query(evaluator, state, p_minus)
            if r_plus != r_minus:
                p_p = p_plus if r_plus else p_minus
                p_f = p_minus if r_plus else p_plus
                new_bp = bisect(evaluator, state, p_p, p_f)
                bp = new_bp
    print(f"  -> {len(state.boundary_pts)} boundary pts\n")


def run_scan(model_path, output_file):
    evaluator = ExpGEvaluator(model_path, seed=MASTER_SEED)
    state = ScanState()

    phase1(evaluator, state)

    if not state.pass_pts or not state.fail_pts:
        print("ERROR: Phase 1 must find at least one PASS and one FAIL.")
        return state

    phase2(evaluator, state)
    phase3(evaluator, state)

    # Compute speed ceiling
    boundary_speeds = [10.0 + bp[2] * 65.0 for bp in state.boundary_pts]
    pass_speeds = [10.0 + pp[2] * 65.0 for pp in state.pass_pts]

    print("=" * 60)
    print("SCAN COMPLETE")
    print("=" * 60)
    print(f"  Total queries    : {state.n_queries}")
    print(f"  Boundary points  : {len(state.boundary_pts)}")
    print(f"  Pass / Fail      : {len(state.pass_pts)} / {len(state.fail_pts)}")
    print(f"  Pass rate        : {len(state.pass_pts) / max(state.n_queries, 1) * 100:.1f}%")
    if boundary_speeds:
        print(f"  Speed ceiling    : {max(boundary_speeds):.1f} mph (max boundary speed)")
        print(f"  Mean boundary spd: {np.mean(boundary_speeds):.1f} mph")
    if pass_speeds:
        print(f"  Max pass speed   : {max(pass_speeds):.1f} mph")

    # Save results
    results = {
        "experiment": "ExpG_revised",
        "model_path": model_path,
        "ndim": NDIM,
        "dimensions": ["lane_width_ft", "num_obstacles", "speed_mph"],
        "ranges": {
            "lane_width_ft": [10, 14],
            "num_obstacles": [4, 10],
            "speed_mph": [10, 75],
        },
        "n_queries": state.n_queries,
        "pass_rate": len(state.pass_pts) / max(state.n_queries, 1),
        "speed_ceiling_mph": max(boundary_speeds) if boundary_speeds else None,
        "mean_boundary_speed_mph": float(np.mean(boundary_speeds)) if boundary_speeds else None,
        "max_pass_speed_mph": max(pass_speeds) if pass_speeds else None,
        "boundary_points_normalized": state.boundary_pts,
        "pass_points_normalized": state.pass_pts,
        "fail_points_normalized": state.fail_pts,
    }

    out_path = os.path.join(ROOT_DIR, output_file)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved: {out_path}")

    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SEMBAS scan for ExpG checkpoint")
    parser.add_argument(
        "--checkpoint",
        default=os.path.join(ROOT_DIR, "models", "ppo_expg_final.zip"),
        help="Path to ExpG checkpoint",
    )
    parser.add_argument(
        "--output",
        default="expg_boundary_scan.json",
        help="Output JSON filename",
    )
    args = parser.parse_args()
    run_scan(args.checkpoint, args.output)
