"""Setup comparison table: Wang et al. (2026) biography-QA experiment vs our reproduction.

    python figures/make_setup_table.py

Writes figures/setup_table.{png,pdf,md,tex} and setup_table_caption.txt.
"Not reported" = not found in the paper (arXiv:2509.26030v2, main text and appendices).
"""
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
INK, INK2, MUTED, RULE = "#1b1f27", "#4a5160", "#7c8392", "#9aa1ad"
NR = "not reported"

ROWS = [  # (setting, paper, ours)
    ("People (classes)", "32,768 (2^15)", "4,096 (2^12)"),
    ("Frequency groups", "16 (groups 0-15)", "13 (groups 0-12)"),
    ("Rarest group", "group 15: 16,384 people", "group 12: 2,048 people"),
    ("A rare person in the data", "6 QA pairs, once per epoch", "same"),
    ("Most frequent vs rarest person", "32,768 : 1", "4,096 : 1"),
    ("Attribute pools", "400 first names, 1,000 surnames, 300 universities, 100 majors, 300 employers",
     "same, plus 200 cities (our choice)"),
    ("Model", "NanoGPT, 160M parameters (12 layers*)",
     "GPT-style, 4 layers, width 256: 4.5M parameters (3.15M without embeddings)"),
    ("Q and K normalization", "RMSNorm*", "same"),
    ("Tokenizer", NR, "word level, built from the data"),
    ("Loss", NR, "answer tokens only"),
    ("Training steps", "10,000", "10,000"),
    ("Batch size", NR, "64 (about 3.7 epochs by step 10,000)"),
    ("Learning rates", NR + " for this task; FineWeb runs: grid search from 2e-4 to 1e-1*",
     "Adam 5e-4, Muon 0.002 (lowest answer loss), fixed for the ablation"),
    ("Schedule", NR, "warmup 200 steps, constant, linear decay over the last 20%"),
    ("Adam", "betas (0.8, 0.95), no weight decay*", "same"),
    ("Muon", "momentum 0.95, no Nesterov, no weight decay*", "same; 5 Newton-Schulz steps in fp32"),
    ("Metric", "first-token accuracy per group", "same; exact match also logged"),
    ("Seeds", NR + " for this task (10 for the spectral analysis, Fig. 2)", "3"),
    ("Hardware", "8 A100 GPUs, 80 GB*", "2 T4 GPUs, 16 GB (Kaggle, free)"),
]
HEADER = ("Setting", "Paper (Wang et al., 2026)", "Ours")
CAPTION = (
    "Setup of the biography-QA experiment in Wang et al. (2026) and in our reproduction. "
    "\"Same\" means we followed the paper; \"not reported\" means we did not find the value in the paper; "
    "* marks settings the paper gives for its FineWeb experiments (Appendices B.1 and C.1, Table 2), "
    "which we assume also hold for this task. "
    "Our data has 8 times fewer people and is less skewed (4,096 : 1 instead of 32,768 : 1), and our model "
    "is about 35 times smaller. Because the paper does not report its batch size, we do not know how many "
    "times its model had seen each rare person by step 10,000, so accuracies at the same step are not "
    "directly comparable; the ranking of the configurations is."
)

# Image
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9.5, "pdf.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
sup = lambda t: t.replace("2^15", r"$2^{15}$").replace("2^12", r"$2^{12}$")
widths = (26, 44, 44)                      # wrap widths in characters
col_x = (0.0, 0.25, 0.625)                 # left edges
lh = 0.165                                 # line height in inches
wrapped = [[textwrap.wrap(c, w) or [""] for c, w in zip(r, widths)] for r in ROWS]
heights = [max(len(c) for c in r) for r in wrapped]
H = 0.55 + lh * (sum(heights) + 0.35 * len(ROWS))
fig = plt.figure(figsize=(8.2, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(0, 8.2); ax.set_ylim(H, 0)
X = [x * 8.2 for x in col_x]
ax.plot([0, 8.2], [0.06, 0.06], color=INK2, linewidth=1.1)
for x, h in zip(X, HEADER):
    ax.text(x, 0.25, h, va="center", ha="left", color=INK2, fontweight="semibold")
ax.plot([0, 8.2], [0.44, 0.44], color=RULE, linewidth=0.6)
y = 0.44 + 0.2 * lh
for (setting, paper, ours), cells, h in zip(ROWS, wrapped, heights):
    for j, (x, lines) in enumerate(zip(X, cells)):
        color = MUTED if (j > 0 and lines[0].startswith(NR)) else (INK2 if j == 0 else INK)
        for k, line in enumerate(lines):
            ax.text(x, y + (k + 0.5) * lh, sup(line), va="center", ha="left", color=color)
    y += lh * (h + 0.35)
ax.plot([0, 8.2], [y, y], color=INK2, linewidth=1.1)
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
