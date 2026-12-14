#!/usr/bin/env python3
"""
Fine-grained checkpoint analysis: train with frequent saves, then evaluate
every checkpoint on both training layouts (seed=42) and validation layouts
(seed=137) to build capability evolution curves.
"""
import glob
import json
import os
import re
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3.common.callbacks import CheckpointCallback

from pipeline_runs.run_fixed_reward import (
    FixedRewardCurriculumEnv,
    FIXED_REWARD_WEIGHTS,
)
from pipeline_runs.anchored_ppo import AnchoredPPO
from rlagent.run_sembas_scan import Evaluator

SPEEDS = list(range(10, 70, 2))
LANES = [10, 11, 12, 13, 14]
OBSTACLES = [4, 5, 6, 7, 8, 9, 10]
EVAL_SEEDS = {"train": 42, "val": 137}


def train(exp_dir, baseline_path):
    with open(os.path.join(exp_dir, "curriculum.json")) as f:
        config = json.load(f)

    stages = config["stages"]
    speed_reward_coeff = config.get("speed_reward_coeff", 1.5)
    max_episode_steps = config.get("max_episode_steps", 600)
    anchor_coef = config.get("anchor_coef", 0.5)
    target_kl = config.get("target_kl", 0.01)
    save_freq = config.get("save_freq", 10_000)
    total_steps = sum(s["steps"] for s in stages)

    print(f"=== {os.path.basename(exp_dir)} (CHECKPOINT ANALYSIS) ===", flush=True)
    print(f"Total steps: {total_steps:,}  save_freq: {save_freq:,}", flush=True)
    print(f"Anchor coef: {anchor_coef}  Target KL: {target_kl}", flush=True)

    model = None

    for si, stage in enumerate(stages):
        print(
            f"\n--- Stage {si}: {stage['name']} ({stage['steps']:,} steps) ---",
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
            save_freq=save_freq,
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


def find_checkpoints(exp_dir):
    """Find all saved checkpoints and sort by training step."""
    patterns = [
        os.path.join(exp_dir, "s*_*_steps.zip"),
        os.path.join(exp_dir, "model_final.zip"),
    ]
    paths = []
    for p in patterns:
        paths.extend(glob.glob(p))

    result = []
    for path in paths:
        basename = os.path.basename(path)
        if basename == "model_final.zip":
            result.append((999_999_999, path))
            continue
        m = re.match(r"s(\d+)_(\d+)_steps\.zip", basename)
        if m:
            stage = int(m.group(1))
            steps = int(m.group(2))
            result.append((steps, path))

    result.sort(key=lambda x: x[0])
    return result


def eval_checkpoint(model_path, seed, seed_name):
    """Evaluate a single checkpoint on the full grid with a given seed."""
    evaluator = Evaluator(model_path, mode="standard", seed=seed)
    passed = 0
    total = 0
    max_speeds = {}
    scenario_results = {}

    for lane in LANES:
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
                scenario_results[f"{lane}_{obs}_{speed}"] = bool(result)
                if result:
                    passed += 1
                    max_pass = speed
            max_speeds[f"{lane}_{obs}"] = max_pass

    mean_max = np.mean(list(max_speeds.values()))
    return {
        "seed_name": seed_name,
        "seed": seed,
        "passed": passed,
        "total": total,
        "pass_rate": passed / total,
        "mean_max_speed": float(mean_max),
        "ceiling": max(max_speeds.values()),
        "max_speeds": max_speeds,
        # Per-scenario pass/fail, keyed "lane_obs_speed". Needed to find
        # exactly which scenarios regressed between two checkpoints, since
        # pass/fail is not always monotonic in speed.
        "scenario_results": scenario_results,
    }


def eval_all_checkpoints(exp_dir, baseline_path):
    """Evaluate baseline + every checkpoint on both train and val seeds."""
    eval_dir = os.path.join(exp_dir, "checkpoint_evals")
    os.makedirs(eval_dir, exist_ok=True)

    checkpoints = find_checkpoints(exp_dir)
    all_models = [("baseline", 0, baseline_path)] + [
        (os.path.basename(p).replace(".zip", ""), steps, p)
        for steps, p in checkpoints
    ]

    print(f"\n=== CHECKPOINT ANALYSIS: {len(all_models)} models ===", flush=True)

    summary = []

    for name, steps, path in all_models:
        print(f"\n--- Evaluating: {name} (step {steps}) ---", flush=True)

        entry = {"name": name, "steps": steps, "path": path}

        for seed_name, seed in EVAL_SEEDS.items():
            out_file = os.path.join(eval_dir, f"{name}_{seed_name}.json")
            if os.path.exists(out_file):
                print(f"  {seed_name} (seed={seed}): cached", flush=True)
                with open(out_file) as f:
                    result = json.load(f)
            else:
                print(f"  {seed_name} (seed={seed}): evaluating...", flush=True)
                result = eval_checkpoint(path, seed, seed_name)
                with open(out_file, "w") as f:
                    json.dump(result, f, indent=2)
                print(
                    f"    pass={result['passed']}/{result['total']} "
                    f"({result['pass_rate']:.1%}) "
                    f"mean_max={result['mean_max_speed']:.1f}",
                    flush=True,
                )

            entry[f"{seed_name}_pass_rate"] = result["pass_rate"]
            entry[f"{seed_name}_mean_max"] = result["mean_max_speed"]
            entry[f"{seed_name}_ceiling"] = result["ceiling"]

        summary.append(entry)

    summary_path = os.path.join(exp_dir, "checkpoint_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUMMARY ===", flush=True)
    print(f"{'Name':<25} {'Step':>7} {'Train%':>7} {'Val%':>7} {'T_mean':>7} {'V_mean':>7}", flush=True)
    print("-" * 65, flush=True)
    for e in summary:
        print(
            f"{e['name']:<25} {e['steps']:>7} "
            f"{e['train_pass_rate']:>6.1%} {e['val_pass_rate']:>6.1%} "
            f"{e['train_mean_max']:>7.1f} {e['val_mean_max']:>7.1f}",
            flush=True,
        )

    bl = summary[0]
    print(f"\nBaseline: train={bl['train_pass_rate']:.1%} val={bl['val_pass_rate']:.1%}", flush=True)
    best_train = max(summary[1:], key=lambda e: e["train_mean_max"])
    best_val = max(summary[1:], key=lambda e: e["val_mean_max"])
    print(
        f"Best train-layout:  {best_train['name']} at step {best_train['steps']} "
        f"({best_train['train_pass_rate']:.1%}, mean={best_train['train_mean_max']:.1f})",
        flush=True,
    )
    print(
        f"Best val-layout:    {best_val['name']} at step {best_val['steps']} "
        f"({best_val['val_pass_rate']:.1%}, mean={best_val['val_mean_max']:.1f})",
        flush=True,
    )
    print(f"\nSummary saved: {summary_path}", flush=True)


if __name__ == "__main__":
    exp_dir = sys.argv[1]
    baseline_path = "models/ppo_exph_final.zip"
    start_from = sys.argv[2] if len(sys.argv) > 2 else baseline_path

    mode = sys.argv[3] if len(sys.argv) > 3 else "all"

    if mode in ("all", "train"):
        train(exp_dir, start_from)
    if mode in ("all", "eval"):
        eval_all_checkpoints(exp_dir, baseline_path)
