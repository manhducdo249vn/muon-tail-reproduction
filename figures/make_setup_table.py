"""Settings table for the biography-QA experiment: Wang et al. (2026) vs our reproduction.

    python figures/make_setup_table.py

Writes figures/setup_table.{png,pdf,md,tex} and setup_table_caption.txt.
"Not reported" = not given in the paper for this task (arXiv:2509.26030v2, Section 4.3).
"""
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
INK, INK2, MUTED, RULE = "#1b1f27", "#4a5160", "#7c8392", "#9aa1ad"
NR = "not reported"

ROWS = [  # (setting, paper, ours); "not reported" = not given in the paper for this task
    ("People", "32,768 (2^15)", "4,096 (2^12)"),
    ("Frequency groups", "16", "13"),
    ("Rarest group", "16,384 people", "2,048 people"),
    ("A rare person per epoch", "6 QA pairs", "same"),
    ("Attribute pools", "400 first names, 1,000 surnames, 300 universities, 100 majors, 300 employers", "same"),
    ("Model", "NanoGPT, 160M", "GPT, 4 layers, 4.5M"),
    ("Training steps", "10,000", "same"),
    ("Batch size", NR, "64"),
    ("Learning rate", NR, "Adam 5e-4, Muon 0.002"),
    ("Schedule", NR, "warmup, constant, linear decay"),
    ("Adam", NR, "betas (0.8, 0.95), no weight decay"),
    ("Muon", NR, "momentum 0.95, 5 Newton-Schulz steps"),
    ("Tokenizer", NR, "word level"),
    ("Loss", NR, "answer tokens only"),
    ("Metric", "first-token accuracy", "same"),
    ("Seeds", NR, "3"),
    ("Hardware", NR, "2 T4 GPUs (Kaggle)"),
]
HEADER = ("Setting", "Paper (Wang et al., 2026)", "Ours")
CAPTION = ("Settings of the biography-QA experiment in Wang et al. (2026) and in our reproduction. "
           "\"Not reported\": not given in the paper for this task; \"same\": as in the paper.")

# Image
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9.5, "pdf.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
sup = lambda t: t.replace("2^15", r"$2^{15}$").replace("2^12", r"$2^{12}$")
widths = (24, 40, 36)                      # wrap widths in characters
col_x = (0.0, 0.28, 0.64)                 # left edges
lh = 0.165                                 # line height in inches
wrapped = [[textwrap.wrap(c, w) or [""] for c, w in zip(r, widths)] for r in ROWS]
heights = [max(len(c) for c in r) for r in wrapped]
H = 0.55 + lh * (sum(heights) + 0.35 * len(ROWS))
fig = plt.figure(figsize=(7.4, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(0, 7.4); ax.set_ylim(H, 0)
X = [x * 7.4 for x in col_x]
ax.plot([0, 7.4], [0.06, 0.06], color=INK2, linewidth=1.1)
for x, h in zip(X, HEADER):
    ax.text(x, 0.25, h, va="center", ha="left", color=INK2, fontweight="semibold")
ax.plot([0, 7.4], [0.44, 0.44], color=RULE, linewidth=0.6)
y = 0.44 + 0.2 * lh
for (setting, paper, ours), cells, h in zip(ROWS, wrapped, heights):
    for j, (x, lines) in enumerate(zip(X, cells)):
        color = MUTED if (j > 0 and lines[0].startswith(NR)) else (INK2 if j == 0 else INK)
        for k, line in enumerate(lines):
            ax.text(x, y + (k + 0.5) * lh, sup(line), va="center", ha="left", color=color)
    y += lh * (h + 0.35)
ax.plot([0, 7.4], [y, y], color=INK2, linewidth=1.1)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"setup_table.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)

# Text versions
md = ["| " + " | ".join(HEADER) + " |", "| --- | --- | --- |"]
md += ["| " + " | ".join(r) + " |" for r in ROWS] + ["", CAPTION]
(OUT / "setup_table.md").write_text("\n".join(md) + "\n")
(OUT / "setup_table_caption.txt").write_text(CAPTION + "\n")
esc = lambda s: s.replace("%", r"\%").replace("2^15", r"$2^{15}$").replace("2^12", r"$2^{12}$")
tex = ["% needs \\usepackage{booktabs} and \\usepackage{tabularx}", r"\begin{table}[t]", r"\centering", r"\small",
       r"\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X@{}}",
       r"\toprule", " & ".join(HEADER) + r" \\", r"\midrule"]
tex += [" & ".join(esc(c) for c in r) + r" \\" for r in ROWS]
tex += [r"\bottomrule", r"\end{tabularx}", r"\caption{" + esc(CAPTION).replace('"', "''") + "}",
        r"\label{tab:setup}", r"\end{table}"]
(OUT / "setup_table.tex").write_text("\n".join(tex) + "\n")
print("wrote setup_table.{png,pdf,md,tex}")
