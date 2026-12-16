"""Figures for the README, from the result files in results/.

    python assets/make_assets.py

Writes assets/{rarest_over_training,which_weights,one_step,simulator_gap,beyond}.png.
Team numbers are read from results/; the paper's numbers are Wang et al. (2026), Table 5;
the simulator numbers are the readouts of muon-demo/index.html at its default settings.
"""
import collections
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"
RES = ROOT / "results"
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
ADAM, MUON, GD, VO, QK = "#2a78d6", "#eb6834", "#9fd9bf", "#2e7d5b", "#8b0029"
CONFIGS = [("muon-vo+ffn", "Muon on V, O, FFN", VO), ("muon", "Muon", MUON), ("adam", "Adam", ADAM), ("muon-qk", "Muon on Q, K", QK)]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#9ca3af", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def fta(folder, name="rarest_group_fta.json"):
    """{(config, step): (mean, [per-seed values])} for the rarest group."""
    rows = json.load(open(RES / folder / "results" / name))
    return {(r["config"], r["step"]): (r["rarest_fta_mean"], r["values"]) for r in rows}


SMALL, BASE = fta("2026-11-28-run2"), fta("2026-11-29-base")
LONG = fta("2026-11-28-run2", "rarest_group_fta_long.json")
PAPER = {"adam": 0.264, "muon-qk": 0.286, "muon-vo+ffn": 0.954, "muon": 0.976}     # Wang et al. (2026), Table 5, group 15


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# 1. rarest-group accuracy over training, small and base
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, data, title in zip(axes, (SMALL, BASE), ("Small (4 layers, 4.5M)", "Base (6 layers, 12.6M)")):
    steps, ends = [2000, 5000, 10000], []
    for cfg, label, color in CONFIGS:
        mean = [100 * data[(cfg, s)][0] for s in steps]
        lo = [100 * min(data[(cfg, s)][1]) for s in steps]
        hi = [100 * max(data[(cfg, s)][1]) for s in steps]
        ax.fill_between(steps, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(steps, mean, "-o", color=color, lw=2.2, ms=5, label=label)
        ends.append(mean[-1])
    ys = sorted(ends, reverse=True)                  # keep end labels at least 4.5 points apart
    for i in range(1, len(ys)):
        ys[i] = min(ys[i], ys[i - 1] - 4.5)
    for v, y in zip(sorted(ends, reverse=True), ys):
        ax.annotate(f"{v:.1f}%", (10000, v), xytext=(10300, y), textcoords="data", va="center", fontsize=9.5, color=INK)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.set_xticks(steps, ["2k", "5k", "10k"])
    ax.set_xlabel("training step")
    ax.set_xlim(1500, 11800)
    ax.grid(axis="y", color=GRID)
axes[0].set_ylabel("rarest-group first-token accuracy (%)")
axes[0].set_ylim(0, 100)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
save(fig, "rarest_over_training.png")

# 2. which weights use Muon: paper vs ours at 10,000 steps
order = [("adam", "Adam only", ADAM), ("muon-qk", "Muon on Q, K", QK), ("muon-vo+ffn", "Muon on V, O, FFN", VO), ("muon", "Muon on all", MUON)]
groups = [("Wang et al.\n160M parameters", {c: 100 * PAPER[c] for c, _, _ in order}),
          ("Our small\n4.5M parameters", {c: 100 * SMALL[(c, 10000)][0] for c, _, _ in order}),
          ("Our base\n12.6M parameters", {c: 100 * BASE[(c, 10000)][0] for c, _, _ in order})]
fig, ax = plt.subplots(figsize=(10, 3.9))
w = 0.2
for j, (cfg, label, color) in enumerate(order):
    xs = [i + (j - 1.5) * w for i in range(len(groups))]
    vals = [g[1][cfg] for g in groups]
    ax.bar(xs, vals, w * 0.92, color=color, label=label)
    for x, v in zip(xs, vals):
        ax.text(x, v + 1.2, f"{v:.1f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(len(groups)), [g[0] for g in groups])
ax.set_ylabel("rarest-group accuracy (%)")
ax.set_ylim(0, 108)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.13))
save(fig, "which_weights.png")

# 3. one update in the one-layer simulator (the slide images, on the axes vs rotated)
imgs = ROOT / "project-page" / "assets"
fig, axes = plt.subplots(3, 2, figsize=(10, 4.2))
for i, (opt, label, color) in enumerate((("gd", "Gradient descent", "#1baf7a"), ("adam", "Simplified Adam", ADAM), ("muon", "Ideal Muon", MUON))):
    for j, case in enumerate(("axes", "rot")):
        ax = axes[i, j]
        ax.imshow(Image.open(imgs / f"onestep_{case}_{opt}.png"))
        ax.set_axis_off()
        if i == 0:
            ax.set_title(["On the axes: one coordinate per fact", "Rotated: facts share coordinates"][j], fontsize=11.5, color=INK)
    axes[i, 0].text(-0.02, 0.5, label, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=11.5, color=color, fontweight="bold")
fig.subplots_adjust(wspace=0.06, hspace=0.12)
save(fig, "one_step.png")

# 4. largest recall gap in the four simulator steps (readouts of muon-demo at default settings)
steps = ["Step 1\non the axes", "Step 2\nrotated", "Step 3\nfrequent facts\nscattered", "Step 4\nMuon with 5-step\nNewton–Schulz"]
gap = {"Gradient descent": ([0.87] * 4, GD), "Adam": ([0.00, 0.21, 0.79, 0.79], ADAM), "Muon": ([0.02, 0.02, 0.02, 0.25], MUON)}
fig, ax = plt.subplots(figsize=(10, 3.6))
for j, (label, (vals, color)) in enumerate(gap.items()):
    xs = [i + (j - 1) * 0.26 for i in range(4)]
    ax.bar(xs, vals, 0.24, color=color, label=label)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(4), steps)
ax.set_ylabel("largest recall gap\n(best − worst fact)")
ax.set_ylim(0, 1.0)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax.legend(loc="upper center", frameon=False, ncol=3, bbox_to_anchor=(0.5, 1.14))
save(fig, "simulator_gap.png")

# 5. beyond the paper: effective rank (small and base) and the 30,000-step schedule
def erank(folder):
    per = collections.defaultdict(list)
    for r in json.load(open(RES / folder / "spectral_rows.json")):
        if r["target"] == "W" and r["run_length"] == 10000 and r["step"] == 10000 and r["config"] in ("adam", "muon"):
            per[(r["config"], r["component"], r["seed"])].append(r["erank"])
    return {(c, comp): st.mean(st.mean(per[(c, comp, s)]) for s in range(3)) for c in ("adam", "muon") for comp in ("vo", "ffn", "qk")}


ER = {"small": erank("2026-11-29-spectral"), "base": erank("2026-11-30-spectral-base")}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
rows = [(comp, size) for comp in ("vo", "ffn", "qk") for size in ("small", "base")]
names = {"vo": "V, O", "ffn": "FFN", "qk": "Q, K"}
for y, (comp, size) in enumerate(reversed(rows)):
    a, m = ER[size][("adam", comp)], ER[size][("muon", comp)]
    a1.plot([a, m], [y, y], color=QK if comp == "qk" else "#c9c7c2", lw=3, zorder=1)
    a1.scatter([a], [y], color=ADAM, s=50, zorder=2, label="Adam" if y == 0 else None)
    a1.scatter([m], [y], color=MUON, s=50, zorder=2, label="Muon" if y == 0 else None)
    a1.text(m + 6, y, f"{m:.0f}", va="center", fontsize=9.5, color=INK)
    a1.text(a - 6, y, f"{a:.0f}", va="center", ha="right", fontsize=9.5, color=MUTED)
a1.set_yticks(range(len(rows)), [f"{names[c]}, {s}" for c, s in reversed(rows)])
a1.set_xlim(0, 370)
a1.set_xlabel("effective rank at 10,000 steps")
a1.set_title("Muon raises the effective rank of every weight", loc="left", fontsize=11.5, color=INK)
a1.legend(frameon=False, loc="lower right")
a1.grid(axis="x", color=GRID)
a1.set_axisbelow(True)
sched = [("10,000-step\nschedule", SMALL[("adam", 10000)][0], SMALL[("muon", 10000)][0]),
         ("30,000-step\nschedule", LONG[("adam", 30000)][0], LONG[("muon", 30000)][0])]
for i, (lab, a, m) in enumerate(sched):
    for j, (v, color, name) in enumerate(((a, ADAM, "Adam"), (m, MUON, "Muon"))):
        x = i + (j - 0.5) * 0.36
        a2.bar(x, 100 * v, 0.34, color=color, label=name if i == 0 else None)
        a2.text(x, 100 * v + 1.5, f"{100 * v:.2f}" if i else f"{100 * v:.1f}", ha="center", fontsize=9.5, color=INK)
a2.set_xticks(range(2), [s[0] for s in sched])
a2.set_ylim(0, 112)
a2.set_ylabel("rarest-group accuracy (%), small")
a2.set_title("With 3× more training, Adam catches up", loc="left", fontsize=11.5, color=INK)
a2.legend(frameon=False, loc="upper left")
a2.grid(axis="y", color=GRID)
a2.set_axisbelow(True)
fig.tight_layout()
save(fig, "beyond.png")
