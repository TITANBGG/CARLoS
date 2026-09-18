"""
Generate poster figures from SEMBAS boundary scan data.

Produces:
  1. boundary_evolution.pdf  — 3-panel showing boundary surface at 3 training stages
  2. volume_metrics.pdf      — Pass/fail volume over iterations (bar chart)
  3. speed_ceiling_track.pdf — Speed ceiling progression across experiments
  4. architecture_diagram.pdf — Pipeline architecture (programmatic)
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patches as mpatches

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))

# Consistent styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "figure.dpi": 300,
})

# Colors
C_PASS = "#2ecc71"
C_FAIL = "#e74c3c"
C_BOUNDARY = "#f39c12"
C_BG = "#fafafa"
STRATEGY_COLORS = {"aggressive": "#e74c3c", "conservative": "#3498db", "exploratory": "#9b59b6"}


def load_scan(name):
    path = os.path.join(ROOT, f"{name}_boundary_scan.json")
    with open(path) as f:
        return json.load(f)


def denorm(pt):
    """Convert normalized [0,1]^3 to physical units."""
    return (
        10.0 + pt[0] * 4.0,   # lane_width_ft
        4.0 + pt[1] * 6.0,    # num_obstacles
        10.0 + pt[2] * 65.0,  # speed_mph
    )


# =========================================================================
# Figure 1: Boundary evolution — 3D scatter across training stages
# =========================================================================
def fig_boundary_evolution():
    scans = [
        ("ExpG (Baseline)", load_scan("expg")),
        ("ExpH (Curriculum)", load_scan("exph")),
        ("ExpK (Framestack)", load_scan("expk")),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5),
                              subplot_kw={"projection": "3d"})
    fig.patch.set_facecolor("white")

    for ax, (label, scan) in zip(axes, scans):
        boundary = [denorm(p) for p in scan["boundary_points_normalized"]]
        passes = [denorm(p) for p in scan["pass_points_normalized"]]
        fails = [denorm(p) for p in scan["fail_points_normalized"]]

        # Plot pass/fail as small transparent dots
        if passes:
            px, py, pz = zip(*passes)
            ax.scatter(px, py, pz, c=C_PASS, alpha=0.15, s=12, label="Pass")
        if fails:
            fx, fy, fz = zip(*fails)
            ax.scatter(fx, fy, fz, c=C_FAIL, alpha=0.15, s=12, label="Fail")

        # Boundary points as larger markers
        if boundary:
            bx, by, bz = zip(*boundary)
            ax.scatter(bx, by, bz, c=C_BOUNDARY, s=50, edgecolors="black",
                      linewidths=0.5, zorder=5, label="Boundary")

        ax.set_xlabel("Lane Width (ft)", fontsize=10, labelpad=8)
        ax.set_ylabel("Obstacles", fontsize=10, labelpad=8)
        ax.set_zlabel("Speed (mph)", fontsize=10, labelpad=8)
        ax.set_xlim(10, 14)
        ax.set_ylim(4, 10)
        ax.set_zlim(10, 75)
        ax.set_title(f"{label}\nCeiling: {scan['speed_ceiling_mph']:.1f} mph | "
                     f"Pass: {scan['pass_rate']:.0%}",
                     fontsize=12, fontweight="bold", pad=10)
        ax.view_init(elev=25, azim=135)
        ax.tick_params(labelsize=8)

    # Shared legend
    handles = [
        mpatches.Patch(color=C_PASS, label="Pass region"),
        mpatches.Patch(color=C_FAIL, label="Fail region"),
        mpatches.Patch(color=C_BOUNDARY, label="Boundary surface"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=12,
               frameon=True, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    path = os.path.join(OUT, "boundary_evolution.pdf")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight",
                facecolor="white", dpi=200)
    print(f"Saved {path}")
    plt.close(fig)


# =========================================================================
# Figure 2: Pass/Fail volume metrics across experiments
# =========================================================================
def fig_volume_metrics():
    experiments = [
        ("ExpG", load_scan("expg")),
        ("ExpH", load_scan("exph")),
        ("ExpJ", load_scan("expj")),
        ("ExpK", load_scan("expk")),
    ]

    labels = []
    pass_counts = []
    fail_counts = []
    ceilings = []
    pass_rates = []

    for name, scan in experiments:
        labels.append(name)
        n_pass = len(scan["pass_points_normalized"])
        n_fail = len(scan["fail_points_normalized"])
        pass_counts.append(n_pass)
        fail_counts.append(n_fail)
        ceilings.append(scan["speed_ceiling_mph"])
        pass_rates.append(scan["pass_rate"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("white")

    x = np.arange(len(labels))
    w = 0.35

    # Panel A: Pass vs Fail counts
    bars1 = ax1.bar(x - w/2, pass_counts, w, color=C_PASS, label="Pass queries",
                    edgecolor="white", linewidth=0.5)
    bars2 = ax1.bar(x + w/2, fail_counts, w, color=C_FAIL, label="Fail queries",
                    edgecolor="white", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="bold")
    ax1.set_ylabel("Number of queries")
    ax1.set_title("Pass/Fail Query Distribution", fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.set_facecolor(C_BG)

    # Panel B: Speed ceiling + pass rate
    color_ceil = "#2c3e50"
    color_rate = "#27ae60"
    ax2.bar(x, ceilings, 0.6, color=color_ceil, alpha=0.8, label="Speed ceiling (mph)")
    ax2.set_ylabel("Speed Ceiling (mph)", color=color_ceil)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontweight="bold")
    ax2.set_title("Speed Ceiling & Pass Rate Progression", fontweight="bold")
    ax2.set_facecolor(C_BG)
    ax2.set_ylim(0, 65)

    ax2b = ax2.twinx()
    ax2b.plot(x, [r * 100 for r in pass_rates], "o-", color=color_rate,
              linewidth=2.5, markersize=8, label="Pass rate (%)")
    ax2b.set_ylabel("Pass Rate (%)", color=color_rate)
    ax2b.set_ylim(0, 100)

    # Combined legend
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=10)

    plt.tight_layout()
    path = os.path.join(OUT, "volume_metrics.pdf")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight",
                facecolor="white", dpi=200)
    print(f"Saved {path}")
    plt.close(fig)


# =========================================================================
# Figure 3: Boundary speed heatmaps — fixed-speed slices
# =========================================================================
def fig_boundary_heatmaps():
    scans = [
        ("ExpG (Baseline)", load_scan("expg")),
        ("ExpH (Curriculum)", load_scan("exph")),
        ("ExpK (Framestack)", load_scan("expk")),
    ]

    speed_slices = [25, 35, 45]  # mph
    speed_tol = 8  # mph tolerance for selecting nearby points

    fig, axes = plt.subplots(len(speed_slices), len(scans),
                              figsize=(15, 13))
    fig.patch.set_facecolor("white")

    for col, (scan_label, scan) in enumerate(scans):
        pass_pts = [denorm(p) for p in scan["pass_points_normalized"]]
        fail_pts = [denorm(p) for p in scan["fail_points_normalized"]]

        for row, target_speed in enumerate(speed_slices):
            ax = axes[row, col]

            # Filter points near this speed slice
            for pts, color, marker, label in [
                (pass_pts, C_PASS, "o", "Pass"),
                (fail_pts, C_FAIL, "x", "Fail"),
            ]:
                nearby = [(lw, obs, spd) for lw, obs, spd in pts
                          if abs(spd - target_speed) < speed_tol]
                if nearby:
                    lws, obss, _ = zip(*nearby)
                    ax.scatter(lws, obss, c=color, marker=marker,
                              s=40, alpha=0.6, label=label)

            ax.set_xlim(9.5, 14.5)
            ax.set_ylim(3.5, 10.5)
            ax.set_facecolor(C_BG)
            ax.grid(True, alpha=0.3)

            if row == 0:
                ax.set_title(scan_label, fontweight="bold", fontsize=13)
            if col == 0:
                ax.set_ylabel(f"~{target_speed} mph\nObstacles", fontweight="bold")
            if row == len(speed_slices) - 1:
                ax.set_xlabel("Lane Width (ft)")
            if row == 0 and col == 0:
                ax.legend(fontsize=9, loc="upper right")

    fig.suptitle("Pass/Fail at Fixed Speed Slices — Failure Region Shrinking",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUT, "boundary_heatmaps.pdf")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight",
                facecolor="white", dpi=200)
    print(f"Saved {path}")
    plt.close(fig)


# =========================================================================
# Figure 4: Pipeline architecture diagram
# =========================================================================
def fig_architecture():
    fig, ax = plt.subplots(1, 1, figsize=(16, 6))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6)
    ax.axis("off")

    box_style = dict(boxstyle="round,pad=0.4", linewidth=1.5)
    font_title = dict(fontsize=13, fontweight="bold", ha="center", va="center")
    font_sub = dict(fontsize=9, ha="center", va="center", color="#555")

    # Main pipeline boxes
    boxes = [
        (1.5, 3.5, "#3498db", "SEMBAS\nBoundary Scan", "Evaluate model\nin 3D scenario space"),
        (5.0, 3.5, "#e67e22", "LLM Curriculum\nDesigner", "3 strategies:\naggr / cons / expl"),
        (8.5, 3.5, "#9b59b6", "Screening\n(Short Train)", "100K steps each\n+ quick SEMBAS"),
        (11.5, 3.5, "#e74c3c", "Selection\nAdv/Cond/Elim", "Best advances\n2nd if close"),
        (14.5, 3.5, "#2ecc71", "Full Training\n+ Validation", "Winner gets\nfull budget"),
    ]

    for x, y, color, title, subtitle in boxes:
        rect = FancyBboxPatch((x - 1.2, y - 0.9), 2.4, 1.8,
                               boxstyle="round,pad=0.15",
                               facecolor=color, alpha=0.15,
                               edgecolor=color, linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y + 0.2, title, color=color, **font_title)
        ax.text(x, y - 0.5, subtitle, **font_sub)

    # Arrows
    arrow_style = dict(arrowstyle="-|>", color="#2c3e50", linewidth=2,
                       mutation_scale=15)
    for x1, x2 in [(2.7, 3.8), (6.2, 7.3), (9.7, 10.3), (12.7, 13.3)]:
        ax.annotate("", xy=(x2, 3.5), xytext=(x1, 3.5),
                    arrowprops=arrow_style)

    # Feedback loop
    ax.annotate("", xy=(1.5, 2.3), xytext=(14.5, 2.3),
                arrowprops=dict(arrowstyle="-|>", color="#7f8c8d",
                               linewidth=1.5, mutation_scale=12,
                               connectionstyle="arc3,rad=0.3",
                               linestyle="--"))
    ax.text(8.0, 1.6, "Iterate until convergence", ha="center",
            fontsize=11, color="#7f8c8d", fontstyle="italic")

    # Title
    ax.text(8.0, 5.5, "Multi-Candidate LLM-Guided Curriculum Pipeline",
            ha="center", fontsize=18, fontweight="bold", color="#2c3e50")

    path = os.path.join(OUT, "architecture.pdf")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight",
                facecolor="white", dpi=200)
    print(f"Saved {path}")
    plt.close(fig)


# =========================================================================
# Figure 5: Pass volume preservation analysis
# =========================================================================
def fig_pass_preservation():
    """Show that pass volume doesn't shrink when failure region contracts."""
    scans = [
        ("ExpG", load_scan("expg")),
        ("ExpH", load_scan("exph")),
        ("ExpK", load_scan("expk")),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("white")

    labels = []
    # Count passes at LOW speeds (< 30 mph) — should stay stable
    low_speed_passes = []
    # Count passes at HIGH speeds (>= 30 mph) — should increase
    high_speed_passes = []
    # Fail counts at high speed — should decrease
    high_speed_fails = []
    total_pass_rates = []

    for name, scan in scans:
        labels.append(name)
        pp = [denorm(p) for p in scan["pass_points_normalized"]]
        fp = [denorm(p) for p in scan["fail_points_normalized"]]

        low_p = sum(1 for _, _, spd in pp if spd < 30)
        high_p = sum(1 for _, _, spd in pp if spd >= 30)
        high_f = sum(1 for _, _, spd in fp if spd >= 30)

        low_speed_passes.append(low_p)
        high_speed_passes.append(high_p)
        high_speed_fails.append(high_f)
        total_pass_rates.append(scan["pass_rate"])

    x = np.arange(len(labels))

    # Panel A: Stacked bar — low-speed passes preserved, high-speed passes grow
    ax1.bar(x, low_speed_passes, 0.5, color="#27ae60", label="Pass (< 30 mph)",
            edgecolor="white")
    ax1.bar(x, high_speed_passes, 0.5, bottom=low_speed_passes,
            color="#2ecc71", alpha=0.7, label="Pass (\u2265 30 mph)",
            edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="bold")
    ax1.set_ylabel("Number of passing scenarios")
    ax1.set_title("Pass Region Preservation", fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.set_facecolor(C_BG)

    # Annotate: low-speed passes stable
    for i, v in enumerate(low_speed_passes):
        ax1.text(i, v / 2, str(v), ha="center", va="center",
                fontweight="bold", color="white", fontsize=12)

    # Panel B: High-speed fail count decreasing
    bars = ax1b_bars = ax2.bar(x, high_speed_fails, 0.5, color=C_FAIL,
                                alpha=0.8, label="Fail (\u2265 30 mph)",
                                edgecolor="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontweight="bold")
    ax2.set_ylabel("Number of failing scenarios (\u2265 30 mph)")
    ax2.set_title("Failure Region Contraction at High Speed", fontweight="bold")
    ax2.set_facecolor(C_BG)

    for i, v in enumerate(high_speed_fails):
        ax2.text(i, v + 1, str(v), ha="center", va="bottom",
                fontweight="bold", fontsize=12)

    if len(high_speed_fails) >= 2:
        pct_reduction = (1 - high_speed_fails[-1] / high_speed_fails[0]) * 100
        ax2.text(len(labels) - 1, high_speed_fails[-1] + 5,
                f"{pct_reduction:+.0f}%", ha="center", color=C_FAIL,
                fontsize=14, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(OUT, "pass_preservation.pdf")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight",
                facecolor="white", dpi=200)
    print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    print("Generating poster figures...")
    fig_boundary_evolution()
    fig_volume_metrics()
    fig_boundary_heatmaps()
    fig_architecture()
    fig_pass_preservation()
    print("\nAll figures generated in", OUT)
