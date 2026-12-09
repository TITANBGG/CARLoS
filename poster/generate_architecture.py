#!/usr/bin/env python3
"""Generate a clean pipeline architecture diagram for the poster."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

fig, ax = plt.subplots(figsize=(16, 7))
fig.patch.set_facecolor("white")
ax.set_xlim(-0.5, 16.2)
ax.set_ylim(-2.2, 5.5)
ax.set_aspect("equal")
ax.axis("off")

# ERAU brand colors
erau_blue = "#03539E"
erau_navy = "#1C2B57"
erau_yellow = "#FFCB06"

# Box colors (pastel versions of brand + complements)
colors = [
    "#D6E8F7",  # light blue - SEMBAS
    "#FFF3CC",  # light yellow - LLM Design
    "#E8D5F0",  # light purple - Screening
    "#FFD6D6",  # light pink - Selection
    "#D4EDDA",  # light green - Training
]
border_colors = [
    "#03539E",  # SEMBAS
    "#D4A017",  # LLM
    "#7B2D8E",  # Screening
    "#C0392B",  # Selection
    "#27AE60",  # Training
]
title_colors = [
    "#03539E",
    "#8B6914",
    "#6C2D82",
    "#C0392B",
    "#1E8449",
]

boxes = [
    {"x": 0, "title": "SEMBAS\nBoundary Scan", "sub": "Map pass/fail\nboundary in 3D"},
    {"x": 3.2, "title": "LLM Curriculum\nDesigner", "sub": "3 agents: classify,\ndiagnose, prescribe"},
    {"x": 6.4, "title": "Screening\n(Short Train)", "sub": "100K steps each\n+ quick SEMBAS"},
    {"x": 9.6, "title": "Selection\nAdv / Cond / Elim", "sub": "Best advances,\n2nd if close"},
    {"x": 12.8, "title": "Full Training\n+ Validation", "sub": "Winner gets\nfull budget"},
]

bw, bh = 2.6, 2.8

for i, b in enumerate(boxes):
    rect = FancyBboxPatch(
        (b["x"], 0.8), bw, bh,
        boxstyle="round,pad=0.15",
        facecolor=colors[i],
        edgecolor=border_colors[i],
        linewidth=2.5,
    )
    ax.add_patch(rect)

    ax.text(
        b["x"] + bw / 2, 2.9,
        b["title"],
        ha="center", va="center",
        fontsize=13, fontweight="bold",
        color=title_colors[i],
    )
    ax.text(
        b["x"] + bw / 2, 1.55,
        b["sub"],
        ha="center", va="center",
        fontsize=10.5, color="#555555",
    )

# Forward arrows between boxes
for i in range(4):
    x_start = boxes[i]["x"] + bw + 0.05
    x_end = boxes[i + 1]["x"] - 0.05
    ax.annotate(
        "",
        xy=(x_end, 2.2), xytext=(x_start, 2.2),
        arrowprops=dict(
            arrowstyle="-|>",
            color=erau_navy,
            lw=2.5,
            mutation_scale=20,
        ),
    )

# Loop-back arrow: goes BELOW the boxes
# From bottom of "Full Training" to bottom of "SEMBAS"
loop_x_start = boxes[4]["x"] + bw / 2
loop_x_end = boxes[0]["x"] + bw / 2
loop_y_top = 0.8  # bottom of boxes
loop_y_bot = -1.0

path_x = [loop_x_start, loop_x_start, loop_x_end, loop_x_end]
path_y = [loop_y_top, loop_y_bot, loop_y_bot, loop_y_top]

ax.plot(path_x[:2], path_y[:2], color=erau_blue, lw=2, linestyle="--", alpha=0.7)
ax.plot(path_x[1:3], path_y[1:3], color=erau_blue, lw=2, linestyle="--", alpha=0.7)
ax.plot(path_x[2:], path_y[2:], color=erau_blue, lw=2, linestyle="--", alpha=0.7)

ax.annotate(
    "",
    xy=(loop_x_end, loop_y_top), xytext=(loop_x_end, loop_y_bot + 0.3),
    arrowprops=dict(
        arrowstyle="-|>",
        color=erau_blue,
        lw=2,
        linestyle="--",
        mutation_scale=18,
    ),
)

ax.text(
    (loop_x_start + loop_x_end) / 2, loop_y_bot - 0.35,
    "Iterate until convergence",
    ha="center", va="top",
    fontsize=12, fontstyle="italic",
    color=erau_blue, alpha=0.8,
)

# Title
ax.text(
    7.75, 4.8,
    "Multi-Candidate LLM-Guided Curriculum Pipeline",
    ha="center", va="center",
    fontsize=18, fontweight="bold",
    color=erau_navy,
)

plt.tight_layout()
out = "poster/architecture.png"
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
print(f"Saved {out}")
plt.close(fig)
