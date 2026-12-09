#!/usr/bin/env python3
"""Generate figures showing training progression across iterations/checkpoints.

Usage:
    python poster/generate_progression_figures.py checkpoint    # fixed_b checkpoint progression
    python poster/generate_progression_figures.py iterative_a   # iterative chain progression
    python poster/generate_progression_figures.py iterative_b
    python poster/generate_progression_figures.py all           # all available
"""
import json
import os
import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

OUT = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "figure.dpi": 300,
})

LANES = [10, 11, 12, 13, 14]
OBSTACLES = [4, 5, 6, 7, 8, 9, 10]


def make_speed_matrix(data):
    mat = np.zeros((len(LANES), len(OBSTACLES)))
    ms = data if isinstance(data, dict) and "max_speeds" not in data else data.get("max_speeds", data)
    for i, lane in enumerate(LANES):
        for j, obs in enumerate(OBSTACLES):
            mat[i, j] = ms.get(f"{lane}_{obs}", 0)
    return mat


def load_checkpoint_progression():
    """Load fixed_b checkpoint eval results + baseline + final."""
    base_dir = "pipeline_runs/fixed_b"
    points = []

    # Baseline (iter 0)
    bl_path = os.path.join(base_dir, "grid_eval_baseline.json")
    if os.path.exists(bl_path):
        with open(bl_path) as f:
            bl = json.load(f)
        bl["label"] = "Baseline\n(0 steps)"
        bl["steps"] = 0
        points.append(bl)

    # Checkpoints
    for ckpt_file in sorted(glob.glob(os.path.join(base_dir, "grid_eval_ckpt_*.json"))):
        with open(ckpt_file) as f:
            data = json.load(f)
        name = os.path.basename(ckpt_file).replace("grid_eval_ckpt_", "").replace(".json", "")
        steps_str = name.split("_")[0].replace("s", "")
        # Parse step count from filename like s0_50000_steps
        parts = name.split("_")
        for p in parts:
            if p.isdigit():
                steps = int(p)
                break
        else:
            steps = 0
        data["label"] = f"{steps//1000}K"
        data["steps"] = steps
        points.append(data)

    # Final trained model
    tr_path = os.path.join(base_dir, "grid_eval_trained.json")
    if os.path.exists(tr_path):
        with open(tr_path) as f:
            tr = json.load(f)
        tr["label"] = "Final\n(350K)"
        tr["steps"] = 350000
        points.append(tr)

    points.sort(key=lambda x: x["steps"])
    # Deduplicate by steps
    seen = set()
    unique = []
    for p in points:
        if p["steps"] not in seen:
            seen.add(p["steps"])
            unique.append(p)
    return unique


def load_iterative_progression(exp_name):
    """Load iterative chain progression."""
    exp_dir = f"pipeline_runs/{exp_name}"
    prog_path = os.path.join(exp_dir, "progression.json")
    if os.path.exists(prog_path):
        with open(prog_path) as f:
            summary = json.load(f)
        # Also load full max_speeds from each iter file
        points = []
        for s in summary:
            idx = s["iter"]
            if idx == 0:
                eval_file = os.path.join(exp_dir, "grid_eval_iter0_baseline.json")
            else:
                eval_file = os.path.join(exp_dir, f"grid_eval_iter{idx}.json")
            if os.path.exists(eval_file):
                with open(eval_file) as f:
                    data = json.load(f)
                data["label"] = f"Iter {idx}"
                data["iter"] = idx
                points.append(data)
        return points

    # Fallback: look for individual eval files
    points = []
    for eval_file in sorted(glob.glob(os.path.join(exp_dir, "grid_eval_iter*.json"))):
        with open(eval_file) as f:
            data = json.load(f)
        name = os.path.basename(eval_file).replace("grid_eval_", "").replace(".json", "")
        idx = int(name.replace("iter", "").replace("_baseline", ""))
        data["label"] = f"Iter {idx}" if "_baseline" not in name else "Baseline"
        data["iter"] = idx
        points.append(data)
    points.sort(key=lambda x: x.get("iter", 0))
    return points


def fig_progression_line(points, title, filename):
    """Line chart showing pass_rate, mean_max_speed, ceiling across iterations."""
    if len(points) < 2:
        print(f"  Skipping {filename} — need at least 2 data points, have {len(points)}")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("white")

    labels = [p["label"] for p in points]
    x = range(len(points))

    # Pass rate
    rates = [p["pass_rate"] * 100 for p in points]
    ax1.plot(x, rates, "o-", color="#2ecc71", linewidth=2.5, markersize=10)
    ax1.fill_between(x, rates[0], rates, alpha=0.15, color="#2ecc71")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylabel("Pass Rate (%)", fontweight="bold")
    ax1.set_title("Pass Rate Progression", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    for i, r in enumerate(rates):
        ax1.annotate(f"{r:.1f}%", (i, r), textcoords="offset points",
                     xytext=(0, 12), ha="center", fontweight="bold", fontsize=11)

    # Mean max speed
    means = [p["mean_max_speed"] for p in points]
    ax2.plot(x, means, "s-", color="#3498db", linewidth=2.5, markersize=10)
    ax2.fill_between(x, means[0], means, alpha=0.15, color="#3498db")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_ylabel("Mean Max Speed (mph)", fontweight="bold")
    ax2.set_title("Mean Max Passing Speed Progression", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    for i, m in enumerate(means):
        ax2.annotate(f"{m:.1f}", (i, m), textcoords="offset points",
                     xytext=(0, 12), ha="center", fontweight="bold", fontsize=11)

    fig.suptitle(title, fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    path = os.path.join(OUT, filename)
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


def fig_heatmap_progression(points, title, filename):
    """Multi-panel heatmaps showing boundary evolution."""
    n = len(points)
    if n < 2:
        print(f"  Skipping {filename} — need at least 2 data points")
        return

    n_show = min(n, 5)
    if n > 5:
        indices = [0] + list(np.linspace(1, n-1, n_show-1, dtype=int))
        points = [points[i] for i in indices]
        n_show = len(points)

    fig, axes = plt.subplots(1, n_show, figsize=(4 * n_show, 5))
    if n_show == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    vmin, vmax = 0, 68
    cmap = plt.cm.RdYlGn

    for ax, p in zip(axes, points):
        mat = make_speed_matrix(p)
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(OBSTACLES)))
        ax.set_xticklabels(OBSTACLES, fontsize=9)
        ax.set_yticks(range(len(LANES)))
        ax.set_yticklabels([f"{l}ft" for l in LANES], fontsize=9)
        ax.set_xlabel("Obstacles", fontsize=10)
        if ax == axes[0]:
            ax.set_ylabel("Lane Width", fontweight="bold")
        rate = p["pass_rate"] * 100
        mean = p["mean_max_speed"]
        ax.set_title(f"{p['label']}\n{rate:.1f}% | {mean:.1f} mph",
                     fontweight="bold", fontsize=11)

        for i in range(len(LANES)):
            for j in range(len(OBSTACLES)):
                val = mat[i, j]
                color = "white" if val < 30 else "black"
                ax.text(j, i, f"{int(val)}", ha="center", va="center",
                        fontsize=8, fontweight="bold", color=color)

    fig.colorbar(im, ax=axes, label="Max Passing Speed (mph)",
                 shrink=0.8, pad=0.02)
    fig.suptitle(title, fontweight="bold", fontsize=15, y=1.02)
    plt.tight_layout()
    path = os.path.join(OUT, filename)
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode in ("checkpoint", "all"):
        print("=== Checkpoint Progression (fixed_b) ===")
        points = load_checkpoint_progression()
        if len(points) >= 2:
            fig_progression_line(points, "Training Progression (fixed_b)",
                                 "progression_line.png")
            fig_heatmap_progression(points, "Boundary Evolution During Training",
                                    "progression_heatmaps.png")
        else:
            print(f"  Only {len(points)} data points — need checkpoint evals to complete")

    if mode in ("iterative_a", "all"):
        print("\n=== Iterative Chain A ===")
        points = load_iterative_progression("iterative_a")
        if len(points) >= 2:
            fig_progression_line(points, "Iterative Refinement (Chain A)",
                                 "iterative_a_progression.png")
            fig_heatmap_progression(points, "Boundary Evolution — Iterative Chain A",
                                    "iterative_a_heatmaps.png")
        else:
            print(f"  Only {len(points)} data points — waiting for results")

    if mode in ("iterative_b", "all"):
        print("\n=== Iterative Chain B ===")
        points = load_iterative_progression("iterative_b")
        if len(points) >= 2:
            fig_progression_line(points, "Iterative Refinement (Chain B)",
                                 "iterative_b_progression.png")
            fig_heatmap_progression(points, "Boundary Evolution — Iterative Chain B",
                                    "iterative_b_heatmaps.png")
        else:
            print(f"  Only {len(points)} data points — waiting for results")

    print("\nDone.")
