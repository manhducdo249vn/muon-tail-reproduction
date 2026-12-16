# Muon Learns Rare Facts Sooner: A Small-Scale Reproduction of "Muon Outperforms Adam in Tail-End Associative Memory Learning"

[![Project page](https://img.shields.io/badge/Project-page-ab1727)](https://manhducdo249vn.github.io/muon-tail/)
[![Paper](https://img.shields.io/badge/arXiv-2509.26030-b31b1b)](https://arxiv.org/abs/2509.26030)
[![Simulator](https://img.shields.io/badge/Demo-one--layer%20simulator-eb6834)](https://manhducdo249vn.github.io/muon-demo/)
[![QA demo](https://img.shields.io/badge/Demo-biography%20QA-2a78d6)](https://manhducdo249vn.github.io/muon-demo/qa/)

This repository contains our reproduction of **"Muon Outperforms Adam in Tail-End Associative Memory Learning"** (Wang et al., ICLR 2026), a course project at Korea University by Do Duc Manh and Amuujin. It includes the training code, the Kaggle notebook, all result logs, the analysis scripts, and the two browser demos.

## Summary

Wang et al. report that Muon learns rare ("tail-end") facts far better than Adam: on the rarest group of a synthetic biography task, after 10,000 steps, Adam reaches 26.4% first-token accuracy and Muon 97.6%. We rebuilt the task at a smaller scale on free Kaggle GPUs, explained the mechanism with a one-layer simulator, and checked the result on two small Transformers with three seeds each.

- **Matches the paper.** Muon learned the rarest facts sooner at both model sizes (32% and 44% fewer errors at 10,000 steps), and the gain came from the V, O and feed-forward weights.
- **Differs from the paper.** With three times more training, Adam caught up to within 0.21 points. In our setting Muon learns rare facts *sooner, not better*.
- **Beyond the paper.** Practical 5-step Muon is only approximately balanced; an even spectrum alone does not explain the gain; and the gain is an average over people, not a rule for each person.

## Method

**One-layer associative memory.** Following §5 of the paper, a question vector $`E_k`$ is mapped to answer probabilities $`f_W(E_k) = \mathrm{softmax}(\tilde E^\top W E_k)`$, and each fact's loss is weighted by its frequency. Adam rescales each coordinate of the update, $`D = \hat m / (\sqrt{\hat v} + \epsilon)`$; Muon replaces the accumulated gradient $`B = U\Sigma V^\top`$ by $`UV^\top`$, setting every singular value to 1. If each fact had its own coordinate, both would push every fact equally. When facts share coordinates (rotated embeddings), only Muon does, because $`\mathrm{polar}(QGR) = Q\;\mathrm{polar}(G)\;R`$ while $`\mathrm{sign}(QGR) \neq Q\;\mathrm{sign}(G)\;R`$.

![One update in the one-layer simulator](assets/one_step.png)

In the simulator (45 facts, 9 frequent ones with 80% of the data, all optimizers compared at the same average loss), Adam's largest recall gap grows as the embeddings are rotated and the frequent facts are scattered among the rare ones, while Muon's stays near zero. With the 5-step Newton–Schulz approximation used in practice, Muon's gap rises from 0.02 to 0.25.

![Largest recall gap in the simulator](assets/simulator_gap.png)

**Transformers.** We generate 4,096 fictional people with six facts each, in 13 frequency groups; the rarest group (2,048 people) sees each fact once per pass through the data. We train a *small* (4 layers, width 256, 4.5M parameters) and a *base* (6 layers, width 384, 12.6M) GPT-style decoder for 10,000 steps with Adam, Muon, and two hybrids that use Muon only on V, O and feed-forward weights, or only on Q and K. Each setting runs with three seeds (24 runs). Learning rates were chosen on the small model by a rule fixed before running (lowest final answer loss, seed 0) and reused on base: Adam 5e-4, Muon 0.002.

## Experimental Results

### Muon learns rare facts sooner

![Rarest-group accuracy over training](assets/rarest_over_training.png)

First-token accuracy (%) on the rarest group at 10,000 steps, mean ± sample standard deviation over three seeds:

| Muon updates | Wang et al. (160M) | Our small (4.5M) | Our base (12.6M) |
| --- | ---: | ---: | ---: |
| None (Adam only) | 26.4 ± 4.8 | 52.2 ± 1.9 | 70.4 ± 1.3 |
| Q and K only | 28.6 ± 3.9 | 47.4 ± 1.7 | 64.9 ± 1.0 |
| V, O and FFN only | 95.4 ± 2.1 | **70.7 ± 0.9** | **86.5 ± 0.9** |
| All hidden matrices (Muon) | 97.6 ± 0.6 | 67.5 ± 0.7 | 83.5 ± 1.0 |

Every Muon seed beats every Adam seed at both sizes (exact permutation test, 3 vs 3, p = 0.05).

### The gain comes from V, O and the feed-forward weights

![Which weights benefit from Muon](assets/which_weights.png)

### Beyond the paper

![Effective rank and the 30,000-step schedule](assets/beyond.png)

- Muon raises the effective rank of every weight matrix, and that of Q and K roughly doubles (76 → 151 on small, 99 → 227 on base), yet Muon on Q and K alone scores about five points below Adam. An even spectrum alone does not explain the gain; the paper also remarks that Q and K become more isotropic without a large gain.
- With three times more training (a separate schedule with its own learning-rate decay), Adam reaches 99.71% and Muon 99.92%. Muon passes 50% at step 12,000, Adam at 14,000: by step 10,000 each rare fact had been seen about 4 times, by step 30,000 about 11.
- Person by person (exact match on six facts, 2,048 rarest people, small models, seed 0), Muon is better for 64%, tied for 26% and worse for 10%.

Possible reasons for the differences, not tested: our models are 13 to 35 times smaller, our data is less skewed (4,096 : 1 instead of 32,768 : 1), our Adam was tuned, and the paper does not report its batch size, tokenizer or learning rates for this task. Not done: the paper's FineWeb ablation, its embedding-angle analysis on Llama, and an SGD baseline.

## Repository Structure

| path | what it is |
| --- | --- |
| `muontail.py` | everything for the biography-QA experiment: data, tokenizer, model, Muon, training, evaluation, self-test |
| `_build.py` | writes `kaggle/bioqa_tail.ipynb` from `muontail.py`; re-run after every change |
| `kaggle/bioqa_tail.ipynb` | the Kaggle notebook (generated, do not edit by hand) |
| `spectral.py` | spectral statistics (entropy, effective rank, top-10 energy, Q75/Q25) of every hidden matrix of every checkpoint |
| `ask.py` | asks an Adam model and a Muon model the same six questions about one person |
| `sim.py`, `check.py` | NumPy versions of the one-layer simulation, used to check the demo |
| `muon-demo/` | the one-layer simulator, live at https://manhducdo249vn.github.io/muon-demo/ |
| `qa-demo/` | the biography QA demo with the real small models, live at https://manhducdo249vn.github.io/muon-demo/qa/ |
| `project-page/` | the project page, live at https://manhducdo249vn.github.io/muon-tail/ |
| `results/` | logs and result tables downloaded from Kaggle, one folder per run (see `results/README.md`) |
| `figures/` | report tables and figures, with the scripts that make them |
| `assets/` | the figures in this README (`python assets/make_assets.py`) |

## Usage

### Run on Kaggle

1. kaggle.com → Create → New Notebook → File → Import Notebook → upload `kaggle/bioqa_tail.ipynb`.
2. Right panel → Session options → Accelerator: **GPU T4 x2**.
3. Run All. The smoke-test cell prints how long each phase will take.
4. At the end, the collect cell gives two download links: results (logs, tables, figures) and checkpoints (for the spectral analysis and the QA demo).

### Run locally

```bash
pip install -r requirements.txt
python3 muontail.py selftest
MUONTAIL_DEVICE=cpu python3 muontail.py train --opt muon --m 10 --steps 3000 --out outputs/try
```

On a Mac use the CPU: on the MPS backend the Muon runs stall after the first evaluation.

### Analyse checkpoints

```bash
python spectral.py RUNS_DIR results/2026-11-29-spectral     # RUNS_DIR = the unzipped checkpoints from Kaggle
python figures/make_spectral_figures.py
python qa-demo/export.py RUNS_DIR                           # rebuilds the QA demo's data and weights
```

## Implementation Details

The implementation is plain PyTorch in one file, `muontail.py`, and runs in fp32 on a T4 (which has no native bf16).

**Follows the paper**

- Data: synthetic people with 7 attributes (name, birth date, birth city, university, major, employer, work city) and 6 QA pairs each. Pool sizes as in the paper: 400 first names, 1,000 surnames, 300 universities, 100 majors, 300 employers.
- Frequencies: group 0 has 1 person, group g has 2^(g-1) people, and each person in group g appears S_g = 2^(m-g) times per epoch.
- Metric: first-token accuracy of the answer, per group, on the training QA pairs (a memory task).
- Optimizers: no weight decay and no Nesterov for either; Adam betas (0.8, 0.95); Muon momentum 0.95, 5 Newton–Schulz steps with coefficients (3.4445, −4.7750, 2.0315), update scaled by sqrt(max(1, rows/cols)). Embeddings, output head and norm gains always use Adam.
- Model: GPT-style decoder with separate Q, K, V, O and RMSNorm on Q and K.

**Our choices (the paper does not say, or the scale forces it)**

- m = 12 (4,096 people) instead of 15 (32,768). The rarest group still sees each person once per epoch.
- Batch 64, 10,000 steps, linear warmup (200 steps), constant, linear decay over the last 20%.
- Word-level tokenizer over the synthetic vocabulary; loss on answer tokens only; one question template per attribute.
- Newton–Schulz in fp32; training in fp32.
- Learning rates chosen by lowest final answer loss (4 values each), seed 0, before looking at rare-group accuracy.
- Decision rule for "Muon beats Adam": every seed of Muon above every seed of Adam (3 vs 3, p = 0.05).
- Exact match (every answer token right) is logged next to first-token accuracy.

**Outputs.** Each run writes `outputs/runs/<name>/`:

- `config.json`: settings, parameter counts, which matrices used Muon;
- `log.jsonl`: one line per evaluation with `step`, `loss` (answer loss), `fta`, `em`, `groups` (`"0"` … `"12"` → `fta`, `em`, `n_people`), `max_logit` per layer and `max_logit_per_head`;
- `ckpt_step{2000,5000,10000}.pt`: fp16 weights, load with

```python
import torch
ck = torch.load("ckpt_step10000.pt")
W = {k: v.float() for k, v in ck["model"].items()}      # e.g. W["blocks.0.attn.v.weight"]
```

Run names: `adam_a<lr>_s<seed>`, `muon_a<adam lr>_m<muon lr>_s<seed>`, and `muon-vo+ffn_…`, `muon-qk_…` for the ablation.

## Citation

The original paper:

```bibtex
@inproceedings{wang2026muon,
  title     = {Muon Outperforms Adam in Tail-End Associative Memory Learning},
  author    = {Wang, Shuche and Zhang, Fengzhuo and Li, Jiaxiang and Du, Cunxiao and
               Du, Chao and Pang, Tianyu and Yang, Zhuoran and Hong, Mingyi and
               Tan, Vincent Y. F.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  note      = {arXiv:2509.26030}
}
```

This reproduction:

```bibtex
@misc{do2026muonrare,
  title  = {Muon Learns Rare Facts Sooner: A Small-Scale Reproduction of
            Muon Outperforms Adam in Tail-End Associative Memory Learning},
  author = {{Do Duc Manh} and {Amuujin}},
  year   = {2026},
  note   = {Course project, Korea University},
  url    = {https://github.com/manhducdo249vn/muon-tail-reproduction}
}
```

## Acknowledgements

This is a course project at Korea University. All experiments ran on free Kaggle GPUs (2 × T4). We wrote the code from the paper’s description; the one-layer setup follows its §5 and Appendix D.

## License

[MIT License](LICENSE)
