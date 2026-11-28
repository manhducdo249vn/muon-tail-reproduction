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
