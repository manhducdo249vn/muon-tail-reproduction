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
rows = []
for label, prefix, pm, ps in CONFIGS:
    rows.append([label] + [f"{m:.3f} ± {s:.3f}" for m, s in (rarest(prefix, s) for s in STEPS)] + [f"{pm:.3f} ± {ps:.3f}"])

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
    for j, cell in enumerate(r):
        ax.text(col_x[j], y, cell, ha="left" if j == 0 else "right", va="center", color=INK)
rule(top - 0.21 - (len(rows) - 1) * row_h - 0.1, 1.1)
# a light divider before the paper column, which comes from a different setup
ax.plot([0.785, 0.785], [top - 0.21 - (len(rows) - 1) * row_h - 0.08, top + 0.04], color=RULE, linewidth=0.6)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"results_table.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05)

# Text versions with the same numbers.
md = ["| " + " | ".join(header) + " |", "| --- | " + " | ".join(["---:"] * (len(header) - 1)) + " |"]
md += ["| " + " | ".join(r) + " |" for r in rows]
(OUT / "results_table.md").write_text("\n".join(md) + "\n")
tex = ["% needs \\usepackage{booktabs}", r"\begin{tabular}{lrrr|r}", r"\toprule",
       " & ".join(header) + r" \\", r"\midrule"]
tex += [" & ".join(c.replace("±", r"$\pm$") for c in r) + r" \\" for r in rows]
tex += [r"\bottomrule", r"\end{tabular}"]
(OUT / "results_table.tex").write_text("\n".join(tex) + "\n")
print("\n".join(md))
