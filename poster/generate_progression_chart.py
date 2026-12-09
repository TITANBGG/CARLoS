#!/usr/bin/env python3
"""Generate a compact training progression chart for the poster."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

OUT = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

erau_blue = "#03539E"
erau_navy = "#1C2B57"
green = "#27ae60"
red = "#c0392b"

base_dir = "pipeline_runs/fixed_b"
baseline = json.load(open(f"{base_dir}/grid_eval_baseline.json"))
ckpts = [
    (0, baseline),
    (50, json.load(open(f"{base_dir}/grid_eval_ckpt_s0_50000_steps.json"))),
    (100, json.load(open(f"{base_dir}/grid_eval_ckpt_s0_100000_steps.json"))),
    (200, json.load(open(f"{base_dir}/grid_eval_ckpt_s0_200000_steps.json"))),
    (350, json.load(open(f"{base_dir}/grid_eval_trained.json"))),
]

steps = [c[0] for c in ckpts]
pass_rates = [c[1]["pass_rate"] * 100 for c in ckpts]
mean_speeds = [c[1]["mean_max_speed"] for c in ckpts]

fig, ax1 = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor("white")
ax1.set_facecolor("#fafafa")

color1 = erau_blue
ax1.plot(steps, pass_rates, "o-", color=color1, linewidth=3, markersize=10,
         label="Pass Rate (%)", zorder=5)
ax1.set_xlabel("Training Steps (K)", fontweight="bold", fontsize=16)
ax1.set_ylabel("Pass Rate (%)", fontweight="bold", fontsize=16, color=color1)
ax1.tick_params(axis="y", labelcolor=color1)

# Baseline reference line
ax1.axhline(y=pass_rates[0], color=red, linestyle="--", alpha=0.5, linewidth=1.5,
            label=f"Baseline ({pass_rates[0]:.1f}%)")

# Highlight peak
peak_idx = np.argmax(pass_rates)
ax1.annotate(f"Peak: {pass_rates[peak_idx]:.1f}%",
             xy=(steps[peak_idx], pass_rates[peak_idx]),
             xytext=(steps[peak_idx] + 40, pass_rates[peak_idx] + 0.8),
             fontsize=13, fontweight="bold", color=green,
             arrowprops=dict(arrowstyle="->", color=green, lw=2),
             zorder=10)

# Shade improvement region
ax1.fill_between(steps, pass_rates[0], pass_rates,
                 where=[p > pass_rates[0] for p in pass_rates],
                 color=green, alpha=0.15)
ax1.fill_between(steps, pass_rates[0], pass_rates,
                 where=[p < pass_rates[0] for p in pass_rates],
                 color=red, alpha=0.1)

# Second axis for mean speed
ax2 = ax1.twinx()
color2 = "#8B6914"
ax2.plot(steps, mean_speeds, "s--", color=color2, linewidth=2.5, markersize=8,
         alpha=0.8, label="Mean Max Speed (mph)")
ax2.set_ylabel("Mean Max Speed (mph)", fontweight="bold", fontsize=16, color=color2)
ax2.tick_params(axis="y", labelcolor=color2)

ax1.set_xlim(-10, 370)
ax1.set_ylim(24, 29.5)
ax2.set_ylim(20.5, 26)

ax1.set_title("Training Progression: Pass Rate and Speed Over Training Steps",
              fontweight="bold", fontsize=17, pad=12)

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=12, loc="lower right",
           framealpha=0.9)

ax1.grid(True, alpha=0.3)
plt.tight_layout()

path = os.path.join(OUT, "training_progression.png")
fig.savefig(path, bbox_inches="tight", facecolor="white")
fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
print(f"Saved {path}")
plt.close(fig)
