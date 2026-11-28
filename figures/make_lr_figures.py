"""Learning-rate sweep figures for the report.

    python figures/make_lr_figures.py

Reads the two archived sweeps (results/2026-11-28-run1 and -run2) and writes
figures/lr_sweep_adam.{png,pdf} and figures/lr_sweep_muon.{png,pdf}.
Selection rule, fixed before the runs: lowest final answer loss, seed 0, 10,000 steps.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
INK, INK2, MUTED, GRID = "#1b1f27", "#4a5160", "#7c8392", "#e3e6ec"
ADAM, MUON = "#2a78d6", "#eb6834"          # same hues as the demo: Adam blue, Muon orange

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c8d2", "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})

def load(run):
    d = json.load(open(ROOT / "results" / run / "results" / "lr_sweep.json"))
    to = lambda m: {float(k): v for k, v in m.items()}
    return to(d["adam"]), to(d["muon"]), d["best_adam"], d["best_muon"]

a1, m1, best_a1, _ = load("2026-11-28-run1")      # Muon sweep used Adam lr 1e-3 for the other weights
a2, m2, best_a2, best_m2 = load("2026-11-28-run2")  # Muon sweep used Adam lr 5e-4
adam = {**a1, **a2}
assert abs(a1[1e-3] - a2[1e-3]) < 1e-9, "the shared Adam point should match across runs"

def fmt(lr):
    return f"{lr:g}".replace("e-0", "e-")

def style(ax, lrs, title, subtitle):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sorted(lrs)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([fmt(x) for x in sorted(lrs)])
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("learning rate (log scale)")
    ax.set_ylabel("final answer loss (lower is better)")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")

def label_points(ax, xs, ys, color_dy=10):
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, color_dy),
                    ha="center", fontsize=8.5, color=INK2)

def mark_chosen(ax, x, y, color, text):
    ax.scatter([x], [y], s=160, facecolor="none", edgecolor=color, linewidth=1.8, zorder=4)
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(0, -24), ha="center",
                fontsize=9, color=INK, fontweight="bold")

SUB = "Small model (3.15M), 10,000 steps, seed 0. Rule fixed before the runs: lowest final answer loss."

# --- Adam -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 3.9))
xs = sorted(adam); ys = [adam[x] for x in xs]
ax.plot(xs, ys, color=ADAM, linewidth=2, marker="o", markersize=7, zorder=3)
label_points(ax, xs, ys)
mark_chosen(ax, best_a2, adam[best_a2], ADAM, f"chosen: {fmt(best_a2)}")
style(ax, xs, f"Adam: lowest answer loss at learning rate {fmt(best_a2)}", SUB)
ax.set_ylim(0.55, 1.45)
ax.text(1.0, -0.27, "First sweep tried 1e-3 to 1e-2; 1e-3 was the edge, so a second sweep added 5e-4 and 2e-4.",
        transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"lr_sweep_adam.{ext}", dpi=200, bbox_inches="tight")

# --- Muon -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.2))
x1 = sorted(m1); y1 = [m1[x] for x in x1]
x2 = sorted(m2); y2 = [m2[x] for x in x2]
ax.plot(x1, y1, color=MUON, linewidth=1.6, linestyle=(0, (4, 3)), marker="o", markersize=7,
        markerfacecolor="white", markeredgewidth=1.6, zorder=3,
        label=f"other weights on Adam at {fmt(best_a1)} (first sweep)")
ax.plot(x2, y2, color=MUON, linewidth=2, marker="o", markersize=7, zorder=3,
        label=f"other weights on Adam at {fmt(best_a2)} (second sweep, used)")
label_points(ax, x1, y1)
label_points(ax, x2, y2, color_dy=-16)
mark_chosen(ax, best_m2, m2[best_m2], MUON, "")
ax.annotate(f"chosen: {fmt(best_m2)}", (best_m2, m2[best_m2]), textcoords="offset points",
            xytext=(0, -32), ha="center", fontsize=9, color=INK, fontweight="bold")
ax.axhline(adam[best_a2], color=ADAM, linewidth=1.2, linestyle=(0, (2, 2)))
ax.text(min(x2), adam[best_a2] + 0.007, f"best Adam run ({fmt(best_a2)}): {adam[best_a2]:.3f}",
        ha="left", va="bottom", fontsize=8.5, color=INK2)
style(ax, set(x1) | set(x2), f"Muon: lowest answer loss at learning rate {fmt(best_m2)}", SUB)
ax.set_ylim(0.38, 0.75)
ax.legend(loc="center right", fontsize=8.5, frameon=False, labelcolor=INK2, bbox_to_anchor=(1.0, 0.62))
ax.text(1.0, -0.25,
        "Muon on the hidden matrices; embeddings, output head and norms on Adam.\n"
        f"0.001 is within {abs(m2[0.001] - m2[best_m2]):.4f} of 0.002, a tie; the rule picks the lower loss.",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"lr_sweep_muon.{ext}", dpi=200, bbox_inches="tight")
print("wrote", *sorted(p.name for p in OUT.glob("lr_sweep_*")))
