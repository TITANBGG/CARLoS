"""
run_grid_sweep.py — 3×3×3 scenario grid sweep with JSON output.

Mirrors the sweep in sembas_evaluator.py __main__ block but writes results
to rlagent/grid_sweep_results.json instead of printing a table.

Usage:
    python rlagent/run_grid_sweep.py
    python -m rlagent.run_grid_sweep

Output:
    rlagent/grid_sweep_results.json
"""

import json
import os

import numpy as np

from rlagent.sembas_evaluator import ScenarioEvaluator

# ── Model checkpoint resolution ───────────────────────────────────────────────
# Prefer the highest Stage (Stage3 > Stage2 > Stage1) and, within a stage,
# the checkpoint with the most training steps.

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CKPT_DIR = os.path.join(_ROOT, "checkpoints")

_PREFERENCE_ORDER = [
    "ppo_Stage3_Hard_282272_steps",
    "ppo_Stage3_Hard_232272_steps",
    "ppo_Stage2_Medium_181920_steps",
    "ppo_Stage2_Medium_131920_steps",
    "ppo_Stage1_Easy_50000_steps",
]


def _find_model_path() -> str:
    for name in _PREFERENCE_ORDER:
        candidate = os.path.join(_CKPT_DIR, name)
        if os.path.exists(candidate + ".zip") or os.path.exists(candidate):
            return candidate
    # Fall back to any .zip in checkpoints that contains "Stage3" or "Stage2"
    for stage in ("Stage3", "Stage2", "Stage1"):
        for fname in sorted(os.listdir(_CKPT_DIR), reverse=True):
            if stage in fname and fname.endswith(".zip"):
                return os.path.join(_CKPT_DIR, fname[:-4])  # strip .zip
    raise FileNotFoundError(
        f"No PPO checkpoint found in {_CKPT_DIR}. "
        "Expected files matching ppo_Stage*.zip."
    )


# ── Grid definition (matches sembas_evaluator __main__) ───────────────────────
# normalised values [0.0, 0.5, 1.0] map to physical ranges via evaluate_vector:
#   x[0] → lane_width  = 10 + x*4     → {10, 12, 14} ft
#   x[1] → num_obs     = 4  + x*6     → { 4,  7, 10}
#   x[2] → speed       = 10 + x*65    → {10, 42.5, 75} mph
_GRID = [0.0, 0.5, 1.0]


def run_sweep(model_path: str, seed: int = 42) -> list[dict]:
    print(f"Loading model: {model_path}")
    evaluator = ScenarioEvaluator(model_path, seed=seed)

    print(f"\n{'='*65}")
    print(f"{'SEMBAS Grid Sweep  —  3×3×3 normalised scenario space':^65}")
    print(f"{'='*65}")
    print(f"  {'lane_width':>10}  {'obstacles':>9}  {'speed_mph':>9}  {'result':>6}")
    print(f"  {'-'*10}  {'-'*9}  {'-'*9}  {'-'*6}")

    records = []
    for xi in _GRID:
        for xj in _GRID:
            for xk in _GRID:
                x = np.array([xi, xj, xk])
                passed = evaluator.evaluate_vector(x)

                lane_width    = 10.0 + xi * 4.0
                num_obstacles = int(round(4.0 + xj * 6.0))
                speed         = 10.0 + xk * 65.0

                tag = "PASS" if passed else "FAIL"
                print(
                    f"  {lane_width:>8.0f} ft  {num_obstacles:>7} obs"
                    f"  {speed:>7.1f}     {tag:>6}"
                )

                records.append({
                    "lane_width":    int(lane_width),
                    "num_obstacles": num_obstacles,
                    "speed":         int(round(speed)),
                    "pass":          passed,
                })

    n_pass = sum(r["pass"] for r in records)
    print(f"  {'-'*10}  {'-'*9}  {'-'*9}  {'-'*6}")
    print(f"\nSummary: {n_pass}/{len(records)} PASS  ({100*n_pass/len(records):.1f}%)\n")

    return records


def main() -> None:
    model_path = _find_model_path()
    records = run_sweep(model_path)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grid_sweep_results.json")
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)

    print(f"Results written to: {out_path}")


if __name__ == "__main__":
    main()
