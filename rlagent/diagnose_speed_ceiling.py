"""
diagnose_speed_ceiling.py — Step-by-step episode tracer for the ~20 mph ceiling.

Runs the Stage3-Hard PPO policy at three fixed speeds (15, 22, 40 mph) and logs
every step: vehicle speed, minimum sensor reading, steering/acceleration action,
and distance moved. The goal is to understand WHY the agent fails above 20 mph:

  • If min_sensor drops to 0 in the first few steps → agent crashes before it
    can react → sensor range / reaction-time hypothesis confirmed.
  • If min_sensor stays high but speed drops rapidly → agent brakes hard then
    stops → "stopped" termination, not collision → different fix needed.
  • If the episode runs many steps but terminates with collision → agent
    navigates for a while then misjudges → spatial resolution / LSTM hypothesis.

Usage (from WSL with rl_venv313 active):
    export SDL_VIDEODRIVER=dummy
    export PYTHONPATH=/mnt/c/Users/lucca/Documents/CARLoS-Agents
    python rlagent/diagnose_speed_ceiling.py

Output: rlagent/speed_ceiling_diagnosis.json
"""

import json
import os
import numpy as np
from stable_baselines3 import PPO

from rlagent.carlos_gym_env import CarlosGymEnv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Use the Stage3-Hard baseline — best-converged PPO policy
CHECKPOINT = os.path.join(
    ROOT_DIR, "checkpoints", "ppo_Stage3_Hard_282272_steps.zip"
)

# Test speeds: one safe, one at the ceiling, two above it
TEST_SPEEDS_MPH = [15, 20, 30, 40]

# Fixed scenario: moderate difficulty, deterministic
LANE_WIDTH_FT  = 12
NUM_OBSTACLES  = 6
SEED           = 42


def run_episode(model, speed_mph: float, seed: int = 42):
    """Run one fully-logged episode at a fixed initial speed."""
    env_seed = (seed * 31337 + LANE_WIDTH_FT * 997 + NUM_OBSTACLES * 101) % (2 ** 31)

    env = CarlosGymEnv(
        seed=env_seed,
        lane_width_ft=LANE_WIDTH_FT,
        num_obstacles=NUM_OBSTACLES,
    )
    obs, _ = env.reset(seed=env_seed)

    # Pin initial speed
    env.vehicle.speed_fps = env.vehicle.mph_to_fps(float(speed_mph))

    trajectory = []
    step = 0
    terminated = truncated = False

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        steering, accel = float(action[0]), float(action[1])

        # Capture state BEFORE the step
        speed_before = env.vehicle.speed_mph
        min_sensor   = float(np.min(obs))
        max_sensor   = float(np.max(obs))
        mean_sensor  = float(np.mean(obs))

        obs, reward, terminated, truncated, info = env.step(action)

        speed_after = env.vehicle.speed_mph
        dist_ft     = (speed_before * env.sim.dt *
                       env.vehicle.mph_to_fps_conversion +
                       speed_after * env.sim.dt *
                       env.vehicle.mph_to_fps_conversion) / 2

        trajectory.append({
            "step":         step,
            "speed_mph":    round(speed_before, 2),
            "min_sensor":   round(min_sensor, 3),
            "max_sensor":   round(max_sensor, 3),
            "mean_sensor":  round(mean_sensor, 3),
            "steering":     round(steering, 4),
            "accel":        round(accel, 4),
            "reward":       round(float(reward), 3),
        })
        step += 1

    env.close()

    outcome = "PASS" if truncated else "FAIL"
    in_lane    = getattr(env.sim, 'vehicle_in_lane', None)
    in_motion  = getattr(env.sim, 'vehicle_in_motion', None)
    collision  = getattr(env.sim, '_collision', None)

    if terminated:
        if collision:
            cause = "COLLISION"
        elif not in_lane:
            cause = "OUT_OF_LANE"
        elif not in_motion:
            cause = "STOPPED"
        else:
            cause = "UNKNOWN"
    else:
        cause = "SURVIVED_200_STEPS"

    return {
        "speed_mph_initial": speed_mph,
        "outcome":           outcome,
        "cause":             cause,
        "n_steps":           step,
        "trajectory":        trajectory,
        # Summary statistics
        "summary": {
            "final_speed_mph":   round(trajectory[-1]["speed_mph"], 2),
            "min_sensor_ever":   round(min(r["min_sensor"] for r in trajectory), 3),
            "mean_min_sensor":   round(np.mean([r["min_sensor"] for r in trajectory]), 3),
            "steps_until_min_sensor_below_10":
                next((r["step"] for r in trajectory if r["min_sensor"] < 10), None),
            "steps_until_min_sensor_below_5":
                next((r["step"] for r in trajectory if r["min_sensor"] < 5), None),
            "mean_steering":     round(np.mean([abs(r["steering"]) for r in trajectory]), 4),
            "mean_accel":        round(np.mean([r["accel"] for r in trajectory]), 4),
        },
    }


def main():
    print(f"Loading checkpoint: {CHECKPOINT}")
    model = PPO.load(CHECKPOINT)
    print("Model loaded.\n")

    print(f"Scenario: lane_width={LANE_WIDTH_FT}ft  obstacles={NUM_OBSTACLES}  seed={SEED}")
    print(f"Sensor range: 120 ft   dt: 0.1 s/step\n")

    results = []
    for speed in TEST_SPEEDS_MPH:
        fps = speed * 5280 / 3600
        lookahead_steps = 120.0 / (fps * 0.1) if fps > 0 else 999
        print(f"─── {speed} mph  (lookahead ≈ {lookahead_steps:.0f} steps)")

        r = run_episode(model, speed_mph=speed, seed=SEED)
        s = r["summary"]

        print(f"    Outcome:        {r['outcome']} ({r['cause']}) after {r['n_steps']} steps")
        print(f"    Final speed:    {s['final_speed_mph']:.1f} mph")
        print(f"    Min sensor:     {s['min_sensor_ever']:.2f} ft  (mean min: {s['mean_min_sensor']:.2f} ft)")
        print(f"    First <10 ft:   step {s['steps_until_min_sensor_below_10']}")
        print(f"    First <5  ft:   step {s['steps_until_min_sensor_below_5']}")
        print(f"    Mean |steer|:   {s['mean_steering']:.4f} rad")
        print(f"    Mean accel:     {s['mean_accel']:.4f}")
        print()

        results.append(r)

    out_path = os.path.join(ROOT_DIR, "rlagent", "speed_ceiling_diagnosis.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Full trajectory data saved to: {out_path}")


if __name__ == "__main__":
    main()
