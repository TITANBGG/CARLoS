"""
Generate poster figures from pipeline run data.

Reads iteration scan data from pipeline_runs/ directories and produces
figures showing boundary evolution, speed ceiling progression, and the
multi-candidate selection process.

Usage:
    python poster/generate_figures.py                    # all available data
    python poster/generate_figures.py --exph-only        # just ExpH
    python poster/generate_figures.py --expk-only        # just ExpK
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "figure.dpi": 300,
})

C_PASS = "#2ecc71"
C_FAIL = "#e74c3c"
C_BOUNDARY = "#f39c12"
C_BG = "#fafafa"
ITER_COLORS = ["#3498db", "#e67e22", "#2ecc71", "#9b59b6", "#e74c3c", "#1abc9c"]


def denorm(pt):
    return (
        10.0 + pt[0] * 4.0,
        4.0 + pt[1] * 6.0,
        10.0 + pt[2] * 65.0,
    )


def load_pipeline_scans(run_dir):
    """Load all completed iteration scans from a pipeline run directory."""
    scans = []
    i = 0
    while True:
        iter_dir = os.path.join(run_dir, f"iteration_{i:03d}")
        if not os.path.isdir(iter_dir):
            break
        for scan_path in [
            os.path.join(iter_dir, "winner", "boundary_scan.json"),
            os.path.join(iter_dir, "boundary_scan.json"),
        ]:
            if os.path.exists(scan_path):
                with open(scan_path) as f:
                    scan = json.load(f)
                scan["_iteration"] = i
                scan["_path"] = scan_path
                scans.append(scan)
                break
        i += 1
    return scans


def load_selection_data(run_dir):
    """Load selection.json from each iteration that has one."""
    selections = []
    i = 0
    while True:
        iter_dir = os.path.join(run_dir, f"iteration_{i:03d}")
        if not os.path.isdir(iter_dir):
            break
        sel_path = os.path.join(iter_dir, "selection.json")
        if os.path.exists(sel_path):
            with open(sel_path) as f:
                sel = json.load(f)
            sel["_iteration"] = i
            selections.append(sel)
        i += 1
    return selections


# =========================================================================
# Figure 1: Boundary evolution across pipeline iterations
# =========================================================================
def fig_boundary_evolution(scans, label_prefix=""):
    if len(scans) < 2:
        print(f"  Skipping boundary_evolution ({label_prefix}): need >= 2 scans, have {len(scans)}")
        return

    n = min(len(scans), 4)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5.5),
                              subplot_kw={"projection": "3d"})
    if n == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    for ax, scan in zip(axes, scans[:n]):
        it = scan["_iteration"]
        boundary = [denorm(p) for p in scan.get("boundary_points_normalized", [])]
        passes = [denorm(p) for p in scan.get("pass_points_normalized", [])]
        fails = [denorm(p) for p in scan.get("fail_points_normalized", [])]

        if passes:
            px, py, pz = zip(*passes)
            ax.scatter(px, py, pz, c=C_PASS, alpha=0.15, s=12, label="Pass")
        if fails:
            fx, fy, fz = zip(*fails)
            ax.scatter(fx, fy, fz, c=C_FAIL, alpha=0.15, s=12, label="Fail")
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
        title = f"Iter {it}" if it > 0 else "Baseline"
        ax.set_title(f"{title}\nCeiling: {scan['speed_ceiling_mph']:.1f} mph | "
                     f"Pass: {scan['pass_rate']:.0%}",
                     fontsize=12, fontweight="bold", pad=10)
        ax.view_init(elev=25, azim=135)
        ax.tick_params(labelsize=8)

    handles = [
        mpatches.Patch(color=C_PASS, label="Pass region"),
        mpatches.Patch(color=C_FAIL, label="Fail region"),
        mpatches.Patch(color=C_BOUNDARY, label="Boundary surface"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=12,
               frameon=True, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    suffix = f"_{label_prefix}" if label_prefix else ""
    path = os.path.join(OUT, f"boundary_evolution{suffix}.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


# =========================================================================
# Figure 2: Speed ceiling progression
# =========================================================================
def fig_speed_ceiling(all_runs):
    """Line chart of speed ceiling over iterations for all experiments."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(C_BG)

    for idx, (name, scans) in enumerate(all_runs.items()):
        if not scans:
            continue
        iters = [s["_iteration"] for s in scans]
        ceilings = [s["speed_ceiling_mph"] for s in scans]
        color = ITER_COLORS[idx % len(ITER_COLORS)]
        ax.plot(iters, ceilings, "o-", color=color, linewidth=2.5,
                markersize=8, label=name)
        for i, (it, c) in enumerate(zip(iters, ceilings)):
            ax.annotate(f"{c:.1f}", (it, c), textcoords="offset points",
                       xytext=(0, 10), ha="center", fontsize=9, color=color,
                       fontweight="bold")

    ax.set_xlabel("Pipeline Iteration", fontweight="bold")
    ax.set_ylabel("Speed Ceiling (mph)", fontweight="bold")
    ax.set_title("Speed Ceiling Progression Across Pipeline Iterations",
                 fontweight="bold", fontsize=16)
    ax.legend(fontsize=12, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0, top=75)

    plt.tight_layout()
    path = os.path.join(OUT, "speed_ceiling_track.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


# =========================================================================
# Figure 3: Speed-slice heatmaps showing boundary shift
# =========================================================================
def fig_speed_slices(scans, label_prefix=""):
    if len(scans) < 2:
        print(f"  Skipping speed_slices ({label_prefix}): need >= 2 scans")
        return

    target_speeds = [25, 35, 45]
    speed_tol = 8
    n_scans = min(len(scans), 4)

    fig, axes = plt.subplots(len(target_speeds), n_scans,
                              figsize=(4.5 * n_scans, 3.5 * len(target_speeds)))
    fig.patch.set_facecolor("white")

    for col, scan in enumerate(scans[:n_scans]):
        it = scan["_iteration"]
        pass_pts = [denorm(p) for p in scan.get("pass_points_normalized", [])]
        fail_pts = [denorm(p) for p in scan.get("fail_points_normalized", [])]

        for row, target_speed in enumerate(target_speeds):
            ax = axes[row, col] if n_scans > 1 else axes[row]

            for pts, color, marker, label in [
                (pass_pts, C_PASS, "o", "Pass"),
                (fail_pts, C_FAIL, "x", "Fail"),
            ]:
                nearby = [(lw, obs) for lw, obs, spd in pts
                          if abs(spd - target_speed) < speed_tol]
                if nearby:
                    lws, obss = zip(*nearby)
                    ax.scatter(lws, obss, c=color, marker=marker,
                              s=40, alpha=0.6, label=label)

            ax.set_xlim(9.5, 14.5)
            ax.set_ylim(3.5, 10.5)
            ax.set_facecolor(C_BG)
            ax.grid(True, alpha=0.3)

            if row == 0:
                title = f"Iter {it}" if it > 0 else "Baseline"
                ax.set_title(f"{title} ({scan['speed_ceiling_mph']:.0f} mph)",
                            fontweight="bold", fontsize=11)
            if col == 0:
                ax.set_ylabel(f"~{target_speed} mph\nObstacles", fontweight="bold")
            if row == len(target_speeds) - 1:
                ax.set_xlabel("Lane Width (ft)")
            if row == 0 and col == 0:
                ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(f"Pass/Fail at Fixed Speed Slices — {label_prefix}",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    suffix = f"_{label_prefix}" if label_prefix else ""
    path = os.path.join(OUT, f"speed_slices{suffix}.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


# =========================================================================
# Figure 4: Multi-candidate selection process
# =========================================================================
def fig_selection_process(selections, label_prefix=""):
    if not selections:
        print(f"  Skipping selection_process ({label_prefix}): no selection data")
        return

    n = min(len(selections), 4)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    decision_colors = {"advance": "#2ecc71", "conditional": "#f39c12", "eliminate": "#e74c3c"}

    for ax, sel in zip(axes, selections[:n]):
        it = sel["_iteration"]
        decisions = sel.get("decisions", [])
        decisions.sort(key=lambda d: -d.get("speed_ceiling_mph", 0))

        strategies = [d.get("strategy", f"c{d['candidate_idx']}") for d in decisions]
        ceilings = [d.get("speed_ceiling_mph", 0) for d in decisions]
        colors = [decision_colors.get(d["decision"], "#95a5a6") for d in decisions]

        bars = ax.barh(range(len(strategies)), ceilings, color=colors,
                       edgecolor="white", linewidth=1.5, height=0.6)
        ax.set_yticks(range(len(strategies)))
        ax.set_yticklabels(strategies, fontweight="bold")
        ax.set_xlabel("Speed Ceiling (mph)")
        ax.set_title(f"Iter {it} Screening", fontweight="bold")
        ax.set_facecolor(C_BG)
        ax.invert_yaxis()

        for i, (bar, dec) in enumerate(zip(bars, decisions)):
            label = dec["decision"].upper()
            ax.text(bar.get_width() + 0.5, i, f"{label} ({bar.get_width():.1f})",
                   va="center", fontsize=9, fontweight="bold",
                   color=decision_colors.get(dec["decision"], "#95a5a6"))

    handles = [mpatches.Patch(color=c, label=l.title())
               for l, c in decision_colors.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=11,
               bbox_to_anchor=(0.5, -0.05))

    fig.suptitle(f"Candidate Screening — {label_prefix}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    suffix = f"_{label_prefix}" if label_prefix else ""
    path = os.path.join(OUT, f"selection_process{suffix}.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


# =========================================================================
# Figure 5: Architecture diagram
# =========================================================================
def fig_architecture():
    fig, ax = plt.subplots(1, 1, figsize=(16, 6))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6)
    ax.axis("off")

    font_title = dict(fontsize=13, fontweight="bold", ha="center", va="center")
    font_sub = dict(fontsize=9, ha="center", va="center", color="#555")

    boxes = [
        (1.5, 3.5, "#3498db", "SEMBAS\nBoundary Scan", "Map pass/fail\nboundary in 3D"),
        (5.0, 3.5, "#e67e22", "LLM Curriculum\nDesigner (K=3)", "3 strategies:\npush / consolidate / broaden"),
        (8.5, 3.5, "#9b59b6", "Screening\n(Short Train)", "100K steps each\n+ quick SEMBAS"),
        (11.5, 3.5, "#e74c3c", "Selection\nAdv/Cond/Elim", "Best advances\n2nd if close"),
        (14.5, 3.5, "#2ecc71", "Full Training\n+ Validation", "Winner gets\nfull budget"),
    ]

    for x, y, color, title, subtitle in boxes:
        from matplotlib.patches import FancyBboxPatch
        rect = FancyBboxPatch((x - 1.2, y - 0.9), 2.4, 1.8,
                               boxstyle="round,pad=0.15",
                               facecolor=color, alpha=0.15,
                               edgecolor=color, linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y + 0.2, title, color=color, **font_title)
        ax.text(x, y - 0.5, subtitle, **font_sub)

    arrow_style = dict(arrowstyle="-|>", color="#2c3e50", linewidth=2,
                       mutation_scale=15)
    for x1, x2 in [(2.7, 3.8), (6.2, 7.3), (9.7, 10.3), (12.7, 13.3)]:
        ax.annotate("", xy=(x2, 3.5), xytext=(x1, 3.5),
                    arrowprops=arrow_style)

    ax.annotate("", xy=(1.5, 2.3), xytext=(14.5, 2.3),
                arrowprops=dict(arrowstyle="-|>", color="#7f8c8d",
                               linewidth=1.5, mutation_scale=12,
                               connectionstyle="arc3,rad=0.3",
                               linestyle="--"))
    ax.text(8.0, 1.6, "Iterate until convergence", ha="center",
            fontsize=11, color="#7f8c8d", fontstyle="italic")

    ax.text(8.0, 5.5, "Multi-Candidate LLM-Guided Curriculum Pipeline",
            ha="center", fontsize=18, fontweight="bold", color="#2c3e50")

    path = os.path.join(OUT, "architecture.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


# =========================================================================
# Figure 6: Pass volume by speed bracket
# =========================================================================
def fig_pass_by_speed(scans, label_prefix=""):
    if len(scans) < 2:
        print(f"  Skipping pass_by_speed ({label_prefix}): need >= 2 scans")
        return

    brackets = [(10, 25), (25, 40), (40, 55), (55, 75)]
    bracket_labels = [f"{lo}-{hi}" for lo, hi in brackets]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(C_BG)

    n = min(len(scans), 4)
    width = 0.8 / n
    x = np.arange(len(brackets))

    for idx, scan in enumerate(scans[:n]):
        it = scan["_iteration"]
        pass_pts = [denorm(p) for p in scan.get("pass_points_normalized", [])]
        counts = []
        for lo, hi in brackets:
            c = sum(1 for _, _, spd in pass_pts if lo <= spd < hi)
            counts.append(c)

        label = f"Iter {it}" if it > 0 else "Baseline"
        offset = (idx - n / 2 + 0.5) * width
        ax.bar(x + offset, counts, width * 0.9,
               color=ITER_COLORS[idx % len(ITER_COLORS)],
               label=f"{label} ({scan['speed_ceiling_mph']:.0f} mph)",
               edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{l} mph" for l in bracket_labels], fontweight="bold")
    ax.set_ylabel("Number of passing scenarios")
    ax.set_title(f"Pass Count by Speed Bracket — {label_prefix}",
                 fontweight="bold", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    suffix = f"_{label_prefix}" if label_prefix else ""
    path = os.path.join(OUT, f"pass_by_speed{suffix}.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  Saved {path}")
    plt.close(fig)


# =========================================================================
# Main
# =========================================================================
if __name__ == "__main__":
    exph_dir = os.path.join(ROOT, "pipeline_runs", "exph_multi")
    expk_dir = os.path.join(ROOT, "pipeline_runs", "expk_multi")

    exph_scans = load_pipeline_scans(exph_dir) if os.path.isdir(exph_dir) else []
    expk_scans = load_pipeline_scans(expk_dir) if os.path.isdir(expk_dir) else []

    print(f"Found {len(exph_scans)} ExpH iterations, {len(expk_scans)} ExpK iterations")

    skip_exph = "--expk-only" in sys.argv
    skip_expk = "--exph-only" in sys.argv

    if not skip_exph and exph_scans:
        print("\n--- ExpH figures ---")
        fig_boundary_evolution(exph_scans, "ExpH")
        fig_speed_slices(exph_scans, "ExpH")
        fig_selection_process(load_selection_data(exph_dir), "ExpH")
        fig_pass_by_speed(exph_scans, "ExpH")

    if not skip_expk and expk_scans:
        print("\n--- ExpK figures ---")
        fig_boundary_evolution(expk_scans, "ExpK")
        fig_speed_slices(expk_scans, "ExpK")
        fig_selection_process(load_selection_data(expk_dir), "ExpK")
        fig_pass_by_speed(expk_scans, "ExpK")

    # Combined figures
    all_runs = {}
    if not skip_exph and exph_scans:
        all_runs["ExpH (standard)"] = exph_scans
    if not skip_expk and expk_scans:
        all_runs["ExpK (framestack)"] = expk_scans
    if all_runs:
        print("\n--- Combined figures ---")
        fig_speed_ceiling(all_runs)

    print("\n--- Architecture ---")
    fig_architecture()

    print(f"\nDone. Figures saved in {OUT}")
