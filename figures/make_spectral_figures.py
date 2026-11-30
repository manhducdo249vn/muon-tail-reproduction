"""Spectral-analysis table and figure for the report.

    python spectral.py ~/Downloads/runs-2 results/2026-11-29-spectral   # once, to compute the rows
    python figures/make_spectral_figures.py

Writes figures/spectral_table.{png,pdf,md,tex} (+ caption) and figures/spectral_over_training.{png,pdf}.
Values: per seed, the mean over layers and over the two matrices of a component; then mean ± sample
std over the 3 seeds. Small model, run 2 (Adam 5e-4, Muon 0.002), 10,000-step runs.
"""
import collections
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
# usage: make_spectral_figures.py [results folder] [file suffix] [model label]
SRC, SUFFIX, MODEL = (sys.argv[1:4] + ["2026-11-29-spectral", "", "small model"][len(sys.argv[1:4]):])
ROWS = json.load(open(ROOT / "results" / SRC / "spectral_rows.json"))
INK, INK2, MUTED, RULE, GRID, AXIS = "#1b1f27", "#4a5160", "#7c8392", "#9aa1ad", "#e6e8ec", "#b8bdc7"
ADAM, MUON = "#2a78d6", "#eb6834"

METRICS = [("entropy", "Entropy ↑", True, "{:.3f}", "{:.3f}"), ("erank", "Effective rank ↑", True, "{:.1f}", "{:.1f}"),
           ("top10", "Top-10 energy ↓", False, "{:.3f}", "{:.3f}"), ("q75_q25", "Q75/Q25 ↓", False, "{:.2f}", "{:.2f}")]
CONFIGS = [("muon-vo+ffn", "Muon on VO + FFN only"), ("muon", "Muon"), ("adam", "Adam"), ("muon-qk", "Muon on QK only")]
COMPS = [("vo", "VO"), ("ffn", "FFN"), ("qk", "QK")]

per = collections.defaultdict(list)
for r in ROWS:
    if r["target"] == "W" and r["run_length"] == 10000:
        per[(r["config"], r["step"], r["component"], r["seed"])].append(r)


def seeds(cfg, step, comp, metric):
    return [st.mean(x[metric] for x in per[(cfg, step, comp, s)]) for s in range(3)]


# ---- table -----------------------------------------------------------------------------------
header = ["Component", "Configuration"] + [m[1] for m in METRICS]
blocks = []
for comp, comp_label in COMPS:
    vals = {cfg: [seeds(cfg, 10000, comp, m[0]) for m in METRICS] for cfg, _ in CONFIGS}
    best = []
    for j, (_, _, higher, _, _) in enumerate(METRICS):
        means = {cfg: st.mean(v[j]) for cfg, v in vals.items()}
        best.append((max if higher else min)(means, key=means.get))
    rows = []
    for i, (cfg, label) in enumerate(CONFIGS):
        cells = [comp_label if i == 0 else "", label]
        bold = [False, False]
        for j, (_, _, _, f, fs) in enumerate(METRICS):
            v = vals[cfg][j]
            cells.append(f"{f.format(st.mean(v))} ± {fs.format(st.stdev(v))}")
            bold.append(best[j] == cfg)
        rows.append((cells, bold))
    blocks.append(rows)

CAPTION = (
    f"Spectral statistics of the trained weight matrices at step 10,000 ({MODEL}), averaged over the "
    "layers and over the two matrices of each component (VO: W_V and W_O; FFN: W_in and W_out; QK: W_Q and W_K); "
    "mean ± standard deviation over 3 seeds. Higher entropy and effective rank, and lower top-10 energy and "
    "Q75/Q25, mean a more even (isotropic) spectrum; the best value in each column of each block is in bold. "
    "Every matrix trained by Muon has a more even spectrum than the same matrix trained by Adam, in every seed, "
    "and the effect follows the optimizer of each matrix: with Muon on QK only, VO and FFN look like Adam; with "
    "Muon on VO + FFN only, QK looks like Adam. The same holds for the learned part W − W0. Only the change in "
    "VO and FFN comes with better recall of rare facts."
)

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "pdf.fonttype": 42})
col_x = [0.0, 0.10, 0.47, 0.61, 0.78, 0.95]          # label columns: left edge; numbers: right edge
row_h = 0.24
n_rows = sum(len(b) for b in blocks)
H = 0.62 + row_h * n_rows + 0.12 * (len(blocks) - 1)
fig = plt.figure(figsize=(8.6, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(H, 0)
line = lambda y, c, w: ax.plot([0, 1], [y, y], color=c, linewidth=w, solid_capstyle="butt")
line(0.05, INK2, 1.1)
for j, h in enumerate(header):
    ax.text(col_x[j], 0.27, h, ha="left" if j < 2 else "right", va="center", color=INK2, fontweight="semibold", fontsize=9.5)
line(0.48, RULE, 0.6)
y = 0.48 + 0.04
for b, rows in enumerate(blocks):
    if b:
        line(y + 0.06, GRID, 0.8); y += 0.12
    for cells, bold in rows:
        y += row_h
        for j, c in enumerate(cells):
            ax.text(col_x[j], y - row_h / 2, c, ha="left" if j < 2 else "right", va="center",
                    color=INK if j else INK2, fontweight="bold" if bold[j] else "normal")
line(y + 0.06, INK2, 1.1)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"spectral_table{SUFFIX}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

md = ["| " + " | ".join(header) + " |", "| --- | --- | " + " | ".join(["---:"] * len(METRICS)) + " |"]
for rows in blocks:
    for cells, bold in rows:
        md.append("| " + " | ".join(f"**{c}**" if b else c for c, b in zip(cells, bold)) + " |")
md += ["", CAPTION]
(OUT / f"spectral_table{SUFFIX}.md").write_text("\n".join(md) + "\n")
(OUT / f"spectral_table{SUFFIX}_caption.txt").write_text(CAPTION + "\n")
tex_c = lambda c, b: (r"\textbf{%s}" % c if b else c).replace("±", r"$\pm$").replace("↑", r"$\uparrow$").replace("↓", r"$\downarrow$")
tex = ["% needs \\usepackage{booktabs}", r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{llrrrr}",
       r"\toprule", " & ".join(tex_c(h, False) for h in header) + r" \\", r"\midrule"]
for b, rows in enumerate(blocks):
    if b:
        tex.append(r"\midrule")
    tex += [" & ".join(tex_c(c, bo) for c, bo in zip(cells, bold)) + r" \\" for cells, bold in rows]
cap = CAPTION.replace("±", r"$\pm$").replace("W_V", "$W_V$").replace("W_O", "$W_O$").replace("W_in", r"$W_\mathrm{in}$") \
    .replace("W_out", r"$W_\mathrm{out}$").replace("W_Q", "$W_Q$").replace("W_K", "$W_K$").replace("W − W0", "$W - W_0$")
tex += [r"\bottomrule", r"\end{tabular}", r"\caption{" + cap + "}", r"\label{tab:spectral%s}" % SUFFIX.replace("_", "-"), r"\end{table}"]
(OUT / f"spectral_table{SUFFIX}.tex").write_text("\n".join(tex) + "\n")

# ---- figure: the four metrics during training, Adam vs Muon, VO and FFN (no text but axis labels) -----
plt.rcParams.update({"axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "xtick.color": MUTED,
                     "ytick.color": MUTED, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.labelsize": 9.5})
steps = [2000, 5000, 10000]
fig, axes = plt.subplots(1, 4, figsize=(10.4, 2.6))
for ax, (metric, label, _, _, _) in zip(axes, METRICS):
    for cfg, color in (("adam", ADAM), ("muon", MUON)):
        for comp, ls, fill in (("vo", "-", color), ("ffn", (0, (4, 2.5)), "white")):
            ys = [st.mean(seeds(cfg, s, comp, metric)) for s in steps]
            ax.plot(steps, ys, color=color, linestyle=ls, linewidth=1.8, marker="o", markersize=5,
                    markerfacecolor=fill, markeredgewidth=1.4)
    ax.set_xticks(steps); ax.set_xticklabels(["2k", "5k", "10k"])
    ax.set_xlabel("training step"); ax.set_ylabel(label.replace(" ↑", "").replace(" ↓", ""))
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout(w_pad=2.2)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"spectral_over_training{SUFFIX}.{ext}", dpi=300, bbox_inches="tight")
print("\n".join(md))
