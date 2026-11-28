# Muon vs Adam on rare facts (course project)

Small-scale reproduction of Wang et al., *Muon Outperforms Adam in Tail-End
Associative Memory Learning* (ICLR 2026, arXiv:2509.26030).

| file | what it is |
| --- | --- |
| `muontail.py` | everything for the biography-QA experiment: data, tokenizer, model, Muon, training, evaluation, self-test |
| `kaggle/bioqa_tail.ipynb` | the Kaggle notebook (generated, do not edit by hand) |
| `_build.py` | writes the notebook from `muontail.py`; re-run after every change |
| `ask.py` | QA demo: asks an Adam model and a Muon model the same 6 questions about one person (`python ask.py ADAM_CKPT MUON_CKPT`) |
| `muon-demo/index.html` | the one-layer simulation demo, live at https://manhducdo249vn.github.io/muon-demo/ |
| `sim.py`, `check.py` | numpy versions of the one-layer simulation, used to check the demo |

## Run on Kaggle

1. kaggle.com → Create → New Notebook → File → Import Notebook → upload `kaggle/bioqa_tail.ipynb`.
2. Right panel → Session options → Accelerator: **GPU T4 x2**.
3. Run All. The smoke-test cell prints how long each phase will take.
4. At the end, the collect cell gives two download links: results (logs, tables, figures)
   and checkpoints (for the spectral analysis and the QA demo).

## Run locally

```bash
python3 muontail.py selftest
MUONTAIL_DEVICE=cpu python3 muontail.py train --opt muon --m 10 --steps 3000 --out outputs/try
```

On a Mac use the CPU: on the MPS backend the Muon runs stall after the first evaluation.

## Follows the paper

- Data: synthetic people with 7 attributes (name, birth date, birth city, university, major,
  employer, work city) and 6 QA pairs each. Pool sizes as in the paper: 400 first names,
  1,000 surnames, 300 universities, 100 majors, 300 employers.
- Frequencies: group 0 has 1 person, group g has 2^(g-1) people, and each person in group g
  appears S_g = 2^(m-g) times per epoch.
- Metric: first-token accuracy of the answer, per group, on the training QA pairs (a memory task).
- Optimizers: no weight decay and no Nesterov for either; Adam betas (0.8, 0.95); Muon momentum
  0.95, 5 Newton–Schulz steps with coefficients (3.4445, −4.7750, 2.0315), update scaled by
  sqrt(max(1, rows/cols)). Embeddings, output head and norm gains always use Adam.
- Model: GPT-style decoder with separate Q, K, V, O and RMSNorm on Q and K.

## Our choices (the paper does not say, or the scale forces it)

- m = 12 (4,096 people) instead of 15 (32,768). The rarest group still sees each person once per epoch.
- Model "small": 4 layers, width 256, 4 heads, 3.15M non-embedding parameters (paper: 160M).
- Batch 64, 10,000 steps, linear warmup (200 steps), constant, linear decay over the last 20%.
- Word-level tokenizer over the synthetic vocabulary; loss on answer tokens only; one question template per attribute.
- Newton–Schulz in fp32 (the T4 has no native bf16); training in fp32.
- Learning rates chosen by lowest final answer loss (4 values each), seed 0, before looking at rare-group accuracy.
- Decision rule for "Muon beats Adam": every seed of Muon above every seed of Adam (3 vs 3, p = 0.05).
- Exact match (every answer token right) is logged next to first-token accuracy.

## Outputs, for whoever analyses them

Each run writes `outputs/runs/<name>/`:

- `config.json`: settings, parameter counts, which matrices used Muon;
- `log.jsonl`: one line per evaluation with `step`, `loss` (answer loss), `fta`, `em`,
  `groups` (`"0"` … `"12"` → `fta`, `em`, `n_people`), `max_logit` per layer and `max_logit_per_head`;
- `ckpt_step{2000,5000,10000}.pt`: fp16 weights, load with

```python
import torch
ck = torch.load("ckpt_step10000.pt")
W = {k: v.float() for k, v in ck["model"].items()}      # e.g. W["blocks.0.attn.v.weight"]
```

Run names: `adam_a<lr>_s<seed>`, `muon_a<adam lr>_m<muon lr>_s<seed>`, and `muon-vo+ffn_…`,
`muon-qk_…` for the ablation.
