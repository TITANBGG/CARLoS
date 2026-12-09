#!/usr/bin/env python3
"""Generate poster figures from fixed-grid evaluation results.

Usage:
    python poster/generate_grid_figures.py <experiment_dir> [label]
    python poster/generate_grid_figures.py pipeline_runs/fixed_b "After Curriculum Training"
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

OUT = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 18,
    "axes.titlesize": 22,
    "axes.labelsize": 18,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

LANES = [10, 11, 12, 13, 14]
OBSTACLES = [4, 5, 6, 7, 8, 9, 10]
SPEEDS = list(range(10, 70, 2))


def load_grid_eval(exp_dir):
    with open(os.path.join(exp_dir, "grid_eval_baseline.json")) as f:
        baseline = json.load(f)
    with open(os.path.join(exp_dir, "grid_eval_trained.json")) as f:
        trained = json.load(f)
    return baseline, trained


def make_speed_matrix(data):
    mat = np.zeros((len(LANES), len(OBSTACLES)))
    for i, lane in enumerate(LANES):
        for j, obs in enumerate(OBSTACLES):
            mat[i, j] = data["max_speeds"].get(f"{lane}_{obs}", 0)
    return mat


def fig_heatmap_comparison(baseline, trained, label):
    bl_mat = make_speed_matrix(baseline)
    tr_mat = make_speed_matrix(trained)

    fig, (ax1, ax2, cax) = plt.subplots(
        1, 3, figsize=(16, 6),
        gridspec_kw={"width_ratios": [1, 1, 0.05]},
    )
    fig.patch.set_facecolor("white")

    vmin, vmax = 0, 68
    cmap = plt.cm.RdYlGn

    for ax, mat, title, data in [
        (ax1, bl_mat, "Before Training (Baseline)", baseline),
        (ax2, tr_mat, f"{label}", trained),
    ]:
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(OBSTACLES)))
        ax.set_xticklabels(OBSTACLES, fontsize=15)
        ax.set_yticks(range(len(LANES)))
        ax.set_yticklabels([f"{l} ft" for l in LANES], fontsize=15)
        ax.set_xlabel("Number of Obstacles", fontweight="bold", fontsize=16)
        ax.set_ylabel("Lane Width", fontweight="bold", fontsize=16)
        ax.set_title(f"{title}\nPass: {data['pass_rate']:.1%}  |  "
                     f"Mean Max: {data['mean_max_speed']:.1f} mph",
                     fontweight="bold", fontsize=16, pad=10)

        for i in range(len(LANES)):
            for j in range(len(OBSTACLES)):
                val = mat[i, j]
                color = "white" if val < 30 else "black"
                ax.text(j, i, f"{int(val)}", ha="center", va="center",
                        fontsize=14, fontweight="bold", color=color)

    fig.colorbar(im, cax=cax, label="Max Passing Speed (mph)")
    fig.subplots_adjust(wspace=0.25)
    path = os.path.join(OUT, "grid_heatmap_comparison.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


def fig_delta_heatmap(baseline, trained, label):
    bl_mat = make_speed_matrix(baseline)
    tr_mat = make_speed_matrix(trained)
    delta = tr_mat - bl_mat

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("white")

    max_abs = max(abs(delta.min()), abs(delta.max()), 4)
    cmap = plt.cm.RdYlGn
    norm = mcolors.TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)

    im = ax.imshow(delta, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(OBSTACLES)))
    ax.set_xticklabels(OBSTACLES, fontsize=15)
    ax.set_yticks(range(len(LANES)))
    ax.set_yticklabels([f"{l} ft" for l in LANES], fontsize=15)
    ax.set_xlabel("Number of Obstacles", fontweight="bold", fontsize=16)
    ax.set_ylabel("Lane Width", fontweight="bold", fontsize=16)

    improved = int((delta > 0).sum())
    regressed = int((delta < 0).sum())
    same = int((delta == 0).sum())
    total_delta = int(delta.sum())
    ax.set_title(f"Change in Max Passing Speed After Training\n"
                 f"Improved: {improved}/35  |  Regressed: {regressed}/35  |  "
                 f"Net: {total_delta:+d} mph",
                 fontweight="bold", fontsize=16, pad=10)

    for i in range(len(LANES)):
        for j in range(len(OBSTACLES)):
            val = delta[i, j]
            sign = "+" if val > 0 else ""
            color = "white" if abs(val) > max_abs * 0.6 else "black"
            ax.text(j, i, f"{sign}{int(val)}", ha="center", va="center",
                    fontsize=15, fontweight="bold", color=color)

    fig.colorbar(im, ax=ax, label="Speed Change (mph)", shrink=0.85)
    plt.tight_layout()
    path = os.path.join(OUT, "grid_delta_heatmap.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


def fig_pass_rate_by_speed(baseline, trained, label):
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fafafa")

    bl_rates, tr_rates = [], []
    for speed in SPEEDS:
        bl_pass = sum(1 for l in LANES for o in OBSTACLES
                      if baseline["max_speeds"].get(f"{l}_{o}", 0) >= speed)
        tr_pass = sum(1 for l in LANES for o in OBSTACLES
                      if trained["max_speeds"].get(f"{l}_{o}", 0) >= speed)
        n = len(LANES) * len(OBSTACLES)
        bl_rates.append(bl_pass / n * 100)
        tr_rates.append(tr_pass / n * 100)

    ax.plot(SPEEDS, bl_rates, "o-", color="#e74c3c", linewidth=3,
            markersize=7, label=f"Before Training ({baseline['pass_rate']:.1%})", alpha=0.85)
    ax.plot(SPEEDS, tr_rates, "s-", color="#2ecc71", linewidth=3,
            markersize=7, label=f"After Training ({trained['pass_rate']:.1%})", alpha=0.85)

    ax.fill_between(SPEEDS, bl_rates, tr_rates,
                     where=[t > b for t, b in zip(tr_rates, bl_rates)],
                     color="#2ecc71", alpha=0.18, label="Improvement")
    ax.fill_between(SPEEDS, bl_rates, tr_rates,
                     where=[t < b for t, b in zip(tr_rates, bl_rates)],
                     color="#e74c3c", alpha=0.18, label="Regression")

    ax.set_xlabel("Target Speed (mph)", fontweight="bold", fontsize=18)
    ax.set_ylabel("Configurations Passing (%)", fontweight="bold", fontsize=18)
    ax.set_title("Pass Rate Across Speed Range",
                 fontweight="bold", fontsize=20)
    ax.legend(fontsize=14, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(10, 68)
    ax.set_ylim(-2, 102)

    plt.tight_layout()
    path = os.path.join(OUT, "grid_pass_by_speed.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


def fig_pass_preservation(baseline, trained, label):
    brackets = [(10, 24, "Low\n10–24 mph"), (24, 38, "Mid\n24–38 mph"),
                (38, 52, "High\n38–52 mph"), (52, 70, "Very High\n52–70 mph")]

    bl_counts, tr_counts, labels = [], [], []
    for lo, hi, lab in brackets:
        bl_n = sum(1 for l in LANES for o in OBSTACLES for s in SPEEDS
                   if lo <= s < hi and baseline["max_speeds"].get(f"{l}_{o}", 0) >= s)
        tr_n = sum(1 for l in LANES for o in OBSTACLES for s in SPEEDS
                   if lo <= s < hi and trained["max_speeds"].get(f"{l}_{o}", 0) >= s)
        bl_counts.append(bl_n)
        tr_counts.append(tr_n)
        labels.append(lab)

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fafafa")

    x = np.arange(len(labels))
    w = 0.35
    bars1 = ax.bar(x - w/2, bl_counts, w, color="#e74c3c", alpha=0.75,
                   label="Before Training", edgecolor="white", linewidth=2)
    bars2 = ax.bar(x + w/2, tr_counts, w, color="#2ecc71", alpha=0.75,
                   label="After Training", edgecolor="white", linewidth=2)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 2,
                    f"{int(h)}", ha="center", va="bottom",
                    fontsize=14, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold", fontsize=14)
    ax.set_ylabel("Passing Scenarios", fontweight="bold", fontsize=18)
    ax.set_title("Pass Preservation Across Speed Brackets",
                 fontweight="bold", fontsize=20)
    ax.legend(fontsize=14, framealpha=0.9)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(OUT, "grid_pass_preservation.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    exp_dir = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else "After Curriculum Training"

    print(f"Loading grid eval from {exp_dir}")
    baseline, trained = load_grid_eval(exp_dir)
    print(f"Baseline: pass={baseline['pass_rate']:.1%} ceiling={baseline['ceiling']} "
          f"mean={baseline['mean_max_speed']:.1f}")
    print(f"Trained:  pass={trained['pass_rate']:.1%} ceiling={trained['ceiling']} "
          f"mean={trained['mean_max_speed']:.1f}")

    fig_heatmap_comparison(baseline, trained, label)
    fig_delta_heatmap(baseline, trained, label)
    fig_pass_rate_by_speed(baseline, trained, label)
    fig_pass_preservation(baseline, trained, label)
    print("\nDone.")
