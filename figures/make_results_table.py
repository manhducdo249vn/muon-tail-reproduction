"""Main results table as an image (PNG for slides, PDF for the report), plus .md and .tex copies.

    python figures/make_results_table.py

Rarest-group (group 12) first-token accuracy, mean ± sample std over seeds 0-2, from
results/2026-11-28-run2 (Adam 5e-4, Muon 0.002, small model, 10,000 steps).
The paper column is Wang et al. (ICLR 2026), group 15 at 10,000 steps, 160M model.
"""
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "results" / "2026-11-28-run2" / "runs"
OUT = ROOT / "figures"
INK, INK2, RULE = "#1b1f27", "#4a5160", "#9aa1ad"
STEPS = [2000, 5000, 10000]
GROUP = "12"

CONFIGS = [  # (label, run-name prefix, paper mean, paper std)
    ("Muon", "muon_a0.0005_m0.002_s", 0.976, 0.006),
    ("Muon on VO + FFN only", "muon-vo+ffn_a0.0005_m0.002_s", 0.954, 0.021),
    ("Adam", "adam_a0.0005_s", 0.264, 0.048),
    ("Muon on QK only", "muon-qk_a0.0005_m0.002_s", 0.286, 0.039),
]


def rarest(prefix, step):
    vals = []
    for seed in range(3):
        log = [json.loads(l) for l in open(RUN / f"{prefix}{seed}" / "log.jsonl")]
        vals.append(next(r for r in log if r["step"] == step)["groups"][GROUP]["fta"])
    return st.mean(vals), st.stdev(vals)


header = ["Configuration"] + [f"Step {s:,}" for s in STEPS] + ["Paper, step 10,000"]
stats = []   # (label, [(mean, std) per column, paper last])
for label, prefix, pm, ps in CONFIGS:
    stats.append((label, [rarest(prefix, s) for s in STEPS] + [(pm, ps)]))
stats.sort(key=lambda r: -r[1][STEPS.index(10000)][0])          # high to low at step 10,000
best = [max(range(len(stats)), key=lambda i: stats[i][1][j][0]) for j in range(len(STEPS) + 1)]
cell = lambda m, s: f"{m:.3f} ± {s:.3f}"
rows = [[label] + [cell(*v) for v in vals] for label, vals in stats]
is_best = lambda i, j: j > 0 and best[j - 1] == i                # j counts the label column

CAPTION = (
    "First-token accuracy on the rarest frequency group (group 12: 2,048 people, each seen once per epoch), "
    "mean ± standard deviation over 3 seeds. Small model (3.15M non-embedding parameters), 4,096 people, "
    "batch 64; Adam learning rate 5e-4, Muon 0.002, chosen by final answer loss. \"Muon on VO + FFN only\" and "
    "\"Muon on QK only\" use Muon for those weight matrices and Adam for all others. Rows are sorted by accuracy "
    "at step 10,000; the highest value in each column is in bold. The last column is from Wang et al. (2026): "
    "group 15 of 2^15 people, 160M model. Its values are not directly comparable with ours, but the grouping is: "
    "Muon on VO + FFN performs like full Muon, and Muon on QK performs like Adam. At step 10,000, every Muon seed "
    "is above every Adam seed."
)

# Image: booktabs-style rules, no title (the caption goes in the report).
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10.5, "pdf.fonttype": 42})
col_x = [0.0, 0.445, 0.595, 0.745, 0.95]
row_h, top = 0.17, 0.92
fig = plt.figure(figsize=(7.4, 1.75))
ax = fig.add_axes([0.02, 0.02, 0.96, 0.96]); ax.axis("off")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
rule = lambda y, lw: ax.plot([0, 1], [y, y], color=RULE if lw < 1 else INK2, linewidth=lw, solid_capstyle="butt")
rule(top + 0.06, 1.1)
for j, h in enumerate(header):
    ax.text(col_x[j], top - 0.02, h, ha="left" if j == 0 else "right", va="center",
            color=INK2, fontsize=9.5, fontweight="semibold")
rule(top - 0.11, 0.6)
for i, r in enumerate(rows):
    y = top - 0.21 - i * row_h
    for j, c in enumerate(r):
        ax.text(col_x[j], y, c, ha="left" if j == 0 else "right", va="center", color=INK,
                fontweight="bold" if is_best(i, j) else "normal")
rule(top - 0.21 - (len(rows) - 1) * row_h - 0.1, 1.1)
# a light divider before the paper column, which comes from a different setup
ax.plot([0.785, 0.785], [top - 0.21 - (len(rows) - 1) * row_h - 0.08, top + 0.04], color=RULE, linewidth=0.6)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"results_table.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05)

# Text versions with the same numbers and the caption.
md = ["| " + " | ".join(header) + " |", "| --- | " + " | ".join(["---:"] * (len(header) - 1)) + " |"]
md += ["| " + " | ".join(f"**{c}**" if is_best(i, j) else c for j, c in enumerate(r)) + " |" for i, r in enumerate(rows)]
md += ["", CAPTION]
(OUT / "results_table.md").write_text("\n".join(md) + "\n")
(OUT / "results_table_caption.txt").write_text(CAPTION + "\n")
tex_cell = lambda c, b: (r"\textbf{%s}" % c if b else c).replace("±", r"$\pm$")
tex_cap = CAPTION.replace("±", r"$\pm$").replace("2^15", r"$2^{15}$").replace('"', "''")
tex = ["% needs \\usepackage{booktabs}", r"\begin{table}[t]", r"\centering", r"\small",
       r"\begin{tabular}{lrrr|r}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
tex += [" & ".join(tex_cell(c, is_best(i, j)) for j, c in enumerate(r)) + r" \\" for i, r in enumerate(rows)]
tex += [r"\bottomrule", r"\end{tabular}", r"\caption{" + tex_cap + "}", r"\label{tab:rarest-group}", r"\end{table}"]
(OUT / "results_table.tex").write_text("\n".join(tex) + "\n")
print("\n".join(md))
