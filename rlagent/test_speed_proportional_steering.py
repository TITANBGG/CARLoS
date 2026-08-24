"""
test_speed_proportional_steering.py — Compare baseline vs speed-proportional steering.

Runs the Stage3-Hard PPO policy at 15, 20, 30, 40, 55, 75 mph with and without
the SpeedProportionalSteeringEnv wrapper. Prints a side-by-side comparison and
saves results to rlagent/sps_test_results.json.

Usage (WSL, rl_venv313 active):
    export SDL_VIDEODRIVER=dummy
    export PYTHONPATH=/mnt/c/Users/lucca/Documents/CARLoS-Agents
    python rlagent/test_speed_proportional_steering.py
"""

import json
import os
import numpy as np
from stable_baselines3 import PPO

from rlagent.carlos_gym_env import CarlosGymEnv
from rlagent.speed_proportional_steering import SpeedProportionalSteeringEnv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT = os.path.join(
    ROOT_DIR, "checkpoints", "ppo_Stage3_Hard_282272_steps.zip"
)

# Test a range of speeds — below, at, and above the known ceiling
TEST_SPEEDS_MPH = [15, 20, 30, 40, 55, 75]

# Run multiple seeds per speed to get a reliable pass rate
SEEDS = [42, 123, 777, 1234, 9999]

LANE_WIDTH_FT = 12
NUM_OBSTACLES  = 6

# Reference speed: midpoint of the policy's training distribution
REFERENCE_SPEED_MPH = 15.0


def run_episode(model, speed_mph: float, seed: int, use_wrapper: bool = False):
    env_seed = (seed * 31337 + LANE_WIDTH_FT * 997 + NUM_OBSTACLES * 101) % (2 ** 31)

    base_env = CarlosGymEnv(
        seed=env_seed,
        lane_width_ft=LANE_WIDTH_FT,
        num_obstacles=NUM_OBSTACLES,
    )
    env = SpeedProportionalSteeringEnv(base_env, reference_speed_mph=REFERENCE_SPEED_MPH) \
          if use_wrapper else base_env

    obs, _ = env.reset(seed=env_seed)
    env.unwrapped.vehicle.speed_fps = env.unwrapped.vehicle.mph_to_fps(float(speed_mph))

    max_steer = 0.0
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        max_steer = max(max_steer, abs(float(action[0])))
        obs, _, terminated, truncated, _ = env.step(action)
        steps += 1

    env.close()

    if terminated:
        sim = base_env.sim
        if getattr(sim, '_collision', False):
            cause = "COLLISION"
        elif not getattr(sim, 'vehicle_in_lane', True):
            cause = "OUT_OF_LANE"
        elif not getattr(sim, 'vehicle_in_motion', True):
            cause = "STOPPED"
        else:
            cause = "UNKNOWN"
    else:
        cause = "SURVIVED"

    return {
        "passed": bool(truncated),
        "cause":  cause,
        "steps":  steps,
        "max_steer": round(max_steer, 4),
    }


def evaluate_speed(model, speed_mph, seeds, use_wrapper):
    results = [run_episode(model, speed_mph, s, use_wrapper) for s in seeds]
    pass_rate = 100.0 * sum(r["passed"] for r in results) / len(results)
    causes = [r["cause"] for r in results if not r["passed"]]
    avg_steps = np.mean([r["steps"] for r in results])
    return pass_rate, causes, avg_steps


def main():
    print(f"Loading: {CHECKPOINT}")
    model = PPO.load(CHECKPOINT)
    print(f"Testing {len(SEEDS)} seeds × {len(TEST_SPEEDS_MPH)} speeds × 2 conditions\n")

    print(f"{'Speed':>6}  {'Baseline pass%':>15}  {'SPS pass%':>10}  {'Delta':>7}  {'Avg steps (SPS)':>16}")
    print("─" * 65)

    all_results = {}
    for speed in TEST_SPEEDS_MPH:
        base_rate, base_causes, base_steps = evaluate_speed(model, speed, SEEDS, False)
        sps_rate,  sps_causes,  sps_steps  = evaluate_speed(model, speed, SEEDS, True)
        delta = sps_rate - base_rate

        print(
            f"{speed:>5}mph  "
            f"{base_rate:>13.0f}%  "
            f"{sps_rate:>9.0f}%  "
            f"{delta:>+6.0f}%  "
            f"{sps_steps:>14.1f} steps"
        )

        all_results[str(speed)] = {
            "speed_mph":     speed,
            "baseline_pass": base_rate,
            "sps_pass":      sps_rate,
            "delta":         delta,
            "baseline_causes": base_causes,
            "sps_causes":      sps_causes,
            "sps_avg_steps":   round(float(sps_steps), 1),
        }

    out_path = os.path.join(ROOT_DIR, "rlagent", "sps_test_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to: {out_path}")
    print("\nNote: if SPS pass% > 0% at speeds above 20 mph, the wrapper")
    print("is breaking through the ceiling WITHOUT any retraining.")


if __name__ == "__main__":
    main()
