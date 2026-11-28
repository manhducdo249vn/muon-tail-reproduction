"""Learning-rate sweep figures for the report (no text inside; explanations go in the captions).

    python figures/make_lr_figures.py

Reads the two archived sweeps (results/2026-11-28-run1 and -run2) and writes
figures/lr_sweep_adam.{png,pdf} and figures/lr_sweep_muon.{png,pdf}.

Encoding, for the captions:
  Adam figure: one line; the ringed point is the chosen rate (5e-4).
  Muon figure: solid line with filled markers = second sweep, other weights on Adam at 5e-4 (used);
               dashed line with open markers = first sweep, other weights on Adam at 1e-3;
               ringed point = chosen rate (0.002);
               blue dotted line = final answer loss of the best Adam run (5e-4).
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
INK2, MUTED, GRID, AXIS = "#3d4350", "#6b7280", "#e6e8ec", "#b8bdc7"
ADAM, MUON = "#2a78d6", "#eb6834"          # same hues as the demo: Adam blue, Muon orange
SIZE = (4.2, 3.1)                          # same size for both, so they sit side by side

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.labelsize": 10.5,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "xtick.major.size": 3, "ytick.major.size": 0, "pdf.fonttype": 42,
})


def load(run):
    d = json.load(open(ROOT / "results" / run / "results" / "lr_sweep.json"))
    to = lambda m: {float(k): v for k, v in m.items()}
    return to(d["adam"]), to(d["muon"]), d["best_adam"], d["best_muon"]


a1, m1, _, _ = load("2026-11-28-run1")              # Muon sweep used Adam lr 1e-3 for the other weights
a2, m2, best_a, best_m = load("2026-11-28-run2")    # Muon sweep used Adam lr 5e-4
adam = {**a1, **a2}
assert abs(a1[1e-3] - a2[1e-3]) < 1e-9, "the shared Adam point should match across runs"


def axes(lrs, ylim):
    fig, ax = plt.subplots(figsize=SIZE)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sorted(lrs)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{x:g}" for x in sorted(lrs)])
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("learning rate")
    ax.set_ylabel("final answer loss")
    return fig, ax


def ring(ax, x, y, color):
    ax.scatter([x], [y], s=170, facecolor="none", edgecolor=color, linewidth=1.6, zorder=4)


def save(fig, name):
    fig.tight_layout(pad=0.4)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# Adam
xs = sorted(adam)
fig, ax = axes(xs, (0.6, 1.4))
ax.plot(xs, [adam[x] for x in xs], color=ADAM, linewidth=2, marker="o", markersize=6.5, zorder=3)
ring(ax, best_a, adam[best_a], ADAM)
save(fig, "lr_sweep_adam")

# Muon
x1, x2 = sorted(m1), sorted(m2)
fig, ax = axes(set(x1) | set(x2), (0.42, 0.72))
ax.axhline(adam[best_a], color=ADAM, linewidth=1.3, linestyle=(0, (1.5, 2)), zorder=2)
ax.plot(x1, [m1[x] for x in x1], color=MUON, linewidth=1.5, linestyle=(0, (4, 3)), marker="o",
        markersize=6.5, markerfacecolor="white", markeredgewidth=1.5, zorder=3)
ax.plot(x2, [m2[x] for x in x2], color=MUON, linewidth=2, marker="o", markersize=6.5, zorder=3)
ring(ax, best_m, m2[best_m], MUON)
save(fig, "lr_sweep_muon")
print("wrote", *sorted(p.name for p in OUT.glob("lr_sweep_*")))


# Table: the same numbers, plus first-token accuracy (all QA pairs and the rarest group) at the
# end of each seed-0 sweep run. The rule used only the loss; accuracy is shown for transparency.
def final(run, name):
    lines = open(ROOT / "results" / run / "runs" / name / "log.jsonl").read().splitlines()
    r = json.loads(lines[-1])
    return r["loss"], r["fta"], r["groups"]["12"]["fta"]

rows = []  # (optimizer, lr, adam lr for other weights, sweep, loss, fta, rarest fta, chosen)
for lr in sorted(adam):
    run = "2026-11-28-run2" if lr in a2 else "2026-11-28-run1"
    sweep = "1, 2" if (lr in a1 and lr in a2) else ("2" if lr in a2 else "1")
    rows.append(("Adam", lr, None, sweep, *final(run, f"adam_a{lr:g}_s0"), lr == best_a))
for lr in sorted(m2):
    rows.append(("Muon", lr, 5e-4, "2", *final("2026-11-28-run2", f"muon_a0.0005_m{lr:g}_s0"), lr == best_m))
for lr in sorted(m1):
    rows.append(("Muon", lr, 1e-3, "1", *final("2026-11-28-run1", f"muon_a0.001_m{lr:g}_s0"), False))
for r in rows:   # the table must agree with the figures
    src = adam if r[0] == "Adam" else (m2 if r[2] == 5e-4 else m1)
    assert abs(src[r[1]] - r[4]) < 1e-9

md = ["| Optimizer | Learning rate | Adam rate, other weights | Sweep | Final answer loss | FTA, all | FTA, rarest group | Chosen |",
      "| --- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |"]
tex = [r"\begin{tabular}{lrrcrrrc}", r"\toprule",
       r"Optimizer & LR & Adam LR (other) & Sweep & Answer loss & FTA (all) & FTA (rarest) & Chosen \\", r"\midrule"]
prev = None
for opt, lr, other, sweep, loss, fta, rare, chosen in rows:
    o = "" if other is None else f"{other:g}"
    md.append(f"| {opt} | {lr:g} | {o or '–'} | {sweep} | {loss:.3f} | {fta:.3f} | {rare:.3f} | {'yes' if chosen else ''} |")
    if prev and prev != opt:
        tex.append(r"\midrule")
    tex.append(f"{opt} & {lr:g} & {o or '--'} & {sweep} & {loss:.3f} & {fta:.3f} & {rare:.3f} & {'yes' if chosen else ''} \\\\")
    prev = opt
tex += [r"\bottomrule", r"\end{tabular}"]
(OUT / "lr_sweep_table.md").write_text("\n".join(md) + "\n")
(OUT / "lr_sweep_table.tex").write_text("% needs \\usepackage{booktabs}\n" + "\n".join(tex) + "\n")
print("wrote lr_sweep_table.md lr_sweep_table.tex")
