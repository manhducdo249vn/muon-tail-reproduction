# Results

Downloaded from the Kaggle notebook (results zip only; checkpoints are shared separately).
Small model (3.15M non-embedding parameters), m = 12 (4,096 people), batch 64.

| folder | date | what ran |
| --- | --- | --- |
| `2026-11-28-run1` | 2026-11-28 | sweep Adam 1e-3..1e-2 and Muon 0.005..0.05; main and ablation at Adam 1e-3, Muon 0.005 (both at the grid edge) |
| `2026-11-28-run2` | 2026-11-28 | sweep Adam 1e-3/5e-4/2e-4 and Muon 0.005/0.002/0.001; main and ablation at Adam 5e-4, Muon 0.002; 30k-step Adam vs Muon |

Run 2 is the one to report. Rarest group (12) first-token accuracy, mean of 3 seeds [min, max]:

| config | step 10000 | step 30000 |
| --- | --- | --- |
| Muon | 0.675 [0.668, 0.683] | 0.999 |
| Muon on VO + FFN only | 0.707 | |
| Adam | 0.522 [0.501, 0.539] | 0.997 |
| Muon on QK only | 0.474 | |

Figures for the learning-rate choice: `figures/lr_sweep_adam.png`, `figures/lr_sweep_muon.png`
(`python figures/make_lr_figures.py`).

## Spectral analysis (`2026-11-29-spectral`)

`python spectral.py ~/Downloads/runs-2 results/2026-11-29-spectral` computes the paper's four statistics
(normalised SVD entropy, effective rank, top-10 energy, Q75/Q25) for every hidden matrix of every run-2
checkpoint, on W and on W − W0 (W0 rebuilt from the seed, checked on all 18 runs).
`python figures/make_spectral_figures.py` turns them into `figures/spectral_table.*` and
`figures/spectral_over_training.*`. Both predictions written in `spectral.py` before computing held in
every seed: Muon-trained VO and FFN matrices have more even spectra than Adam-trained ones, and the
effect follows the optimizer of each matrix.

## Base model (`2026-11-29-base`, `2026-11-30-spectral-base`)

`2026-11-29-base` is Amuujin's base-model run (6 layers, width 384; Adam 5e-4 and Muon 0.002 reused from
the small model; 10k steps, 3 seeds), from the shared Drive folder. Rarest-group FTA at 10k steps:
Muon on VO + FFN 0.865, Muon 0.835, Adam 0.704, Muon on QK 0.649. `2026-11-30-spectral-base` is
`spectral.py` on its checkpoints; table in `figures/spectral_table_base.*`. One seed's rebuilt init differs
from the checkpoint in one value by one fp16 rounding step (a different CPU), so the check allows that.
