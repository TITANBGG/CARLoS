#!/usr/bin/env python3
"""
Anchored training: fixed_b's proven curriculum + L2 weight anchoring + KL constraint.

Uses AnchoredPPO to penalize parameter drift from baseline, preventing
catastrophic forgetting during curriculum retraining.
"""
import json
import os
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3.common.callbacks import CheckpointCallback

from pipeline_runs.run_fixed_reward import (
    FixedRewardCurriculumEnv,
    Evaluator,
    FIXED_REWARD_WEIGHTS,
)
from pipeline_runs.anchored_ppo import AnchoredPPO


def train(exp_dir, baseline_path):
    with open(os.path.join(exp_dir, "curriculum.json")) as f:
        config = json.load(f)

    stages = config["stages"]
    speed_reward_coeff = config.get("speed_reward_coeff", 1.5)
    max_episode_steps = config.get("max_episode_steps", 600)
    anchor_coef = config.get("anchor_coef", 0.5)
    target_kl = config.get("target_kl", 0.01)
    total_steps = sum(s["steps"] for s in stages)

    print(f"=== {os.path.basename(exp_dir)} (ANCHORED) ===", flush=True)
    print(f"Speed reward: {speed_reward_coeff}", flush=True)
    print(f"Total steps: {total_steps:,}", flush=True)
    print(f"Reward: FIXED {FIXED_REWARD_WEIGHTS}", flush=True)
    print(f"Obstacles: DETERMINISTIC (eval-matching seeds)", flush=True)
    print(f"Anchor coef: {anchor_coef}", flush=True)
    print(f"Target KL: {target_kl}", flush=True)

    model = None

    for si, stage in enumerate(stages):
        print(
            f"\n--- Stage {si}: {stage['name']} ({stage['steps']:,} steps) ---",
            flush=True,
        )
        print(
            f"  lanes={stage['lanes']} obs={stage['obstacles']} "
            f"speed={stage['speed_range']} lr={stage['lr']}",
            flush=True,
        )

        env = FixedRewardCurriculumEnv(
            lanes=stage["lanes"],
            obstacles=stage["obstacles"],
            speed_range=stage["speed_range"],
            oversample_frac=stage.get("oversample_frac", 0.0),
            oversample_range=stage.get("oversample_range"),
            max_episode_steps=max_episode_steps,
            speed_reward_coeff=speed_reward_coeff,
        )

        if model is None:
            model = AnchoredPPO.load(
                baseline_path,
                env=env,
                custom_objects={
                    "anchor_coef": anchor_coef,
                    "target_kl": target_kl,
                },
            )
            model.anchor_coef = anchor_coef
            model.target_kl = target_kl
            model.freeze_anchor()
            print(f"  Anchor frozen from: {baseline_path}", flush=True)
        else:
            model.set_env(env)

        model.learning_rate = stage["lr"]
        model.ent_coef = stage.get("ent_coef", 0.01)

        cb = CheckpointCallback(
            save_freq=50_000,
            save_path=exp_dir,
            name_prefix=f"s{si}",
            verbose=0,
        )
        model.learn(
            total_timesteps=stage["steps"],
            callback=cb,
            reset_num_timesteps=(si == 0),
        )

    final_path = os.path.join(exp_dir, "model_final.zip")
    model.save(final_path)
    print(f"\nTraining complete: {final_path}", flush=True)
    return final_path


def grid_eval(exp_dir, baseline_path, trained_path):
    SPEEDS = list(range(10, 70, 2))
    LANES = [10, 11, 12, 13, 14]
    OBSTACLES = [4, 5, 6, 7, 8, 9, 10]

    print("\n=== GRID EVAL ===", flush=True)

    for name, path in [("baseline", baseline_path), ("trained", trained_path)]:
        out_file = os.path.join(exp_dir, f"grid_eval_{name}.json")
        if os.path.exists(out_file):
            print(f"  Skipping {name} — already exists", flush=True)
            continue

        print(f"  Evaluating {name}...", flush=True)
        evaluator = Evaluator(path, mode="standard", seed=42)
        passed = 0
        total = 0
        max_speeds = {}

        for li, lane in enumerate(LANES):
            for obs in OBSTACLES:
                max_pass = 0
                for speed in SPEEDS:
                    lane_n = (lane - 10) / 4.0
                    obs_n = (obs - 4) / 6.0
                    speed_n = (speed - 10) / 65.0
                    result = evaluator.evaluate_vector(
                        np.array([lane_n, obs_n, speed_n])
                    )
                    total += 1
                    if result:
                        passed += 1
                        max_pass = speed
                max_speeds[(lane, obs)] = max_pass
            print(f"    {name} lane {lane}: {li+1}/5 done", flush=True)

        mean_max = np.mean(list(max_speeds.values()))
        ceiling = max(max_speeds.values())
        print(
            f"  {name}: pass={passed}/{total} ({passed/total:.1%}) "
            f"ceiling={ceiling} mean_max={mean_max:.1f}",
            flush=True,
        )

        results = {
            "name": name,
            "passed": passed,
            "total": total,
            "pass_rate": passed / total,
            "ceiling": ceiling,
            "mean_max_speed": float(mean_max),
            "max_speeds": {f"{k[0]}_{k[1]}": v for k, v in max_speeds.items()},
        }
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

    bl = json.load(open(os.path.join(exp_dir, "grid_eval_baseline.json")))
    tr = json.load(open(os.path.join(exp_dir, "grid_eval_trained.json")))

    total_delta = 0
    improved = 0
    regressed = 0
    same = 0
    for k in bl["max_speeds"]:
        b_val = bl["max_speeds"][k]
        t_val = tr["max_speeds"].get(k, 0)
        total_delta += t_val - b_val
        if t_val > b_val:
            improved += 1
        elif t_val < b_val:
            regressed += 1
        else:
            same += 1

    print(
        f"\n  RESULT: improved={improved}/35  regressed={regressed}/35  "
        f"same={same}/35",
        flush=True,
    )
    print(f"  Total speed delta: {total_delta:+d} mph", flush=True)
    print(
        f"  Baseline: {bl['pass_rate']:.1%} pass, ceiling={bl['ceiling']}, "
        f"mean={bl['mean_max_speed']:.1f}",
        flush=True,
    )
    print(
        f"  Trained:  {tr['pass_rate']:.1%} pass, ceiling={tr['ceiling']}, "
        f"mean={tr['mean_max_speed']:.1f}",
        flush=True,
    )
    print("\nDone!", flush=True)


if __name__ == "__main__":
    exp_dir = sys.argv[1]
    baseline_path = "models/ppo_exph_final.zip"
    start_from = sys.argv[2] if len(sys.argv) > 2 else baseline_path

    trained_path = train(exp_dir, start_from)
    grid_eval(exp_dir, baseline_path, trained_path)
