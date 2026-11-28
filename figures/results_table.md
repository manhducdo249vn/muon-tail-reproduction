| Configuration | Step 2,000 | Step 5,000 | Step 10,000 | Paper, step 10,000 |
| --- | ---: | ---: | ---: | ---: |
| Muon on VO + FFN only | **0.080 ± 0.001** | **0.199 ± 0.003** | **0.707 ± 0.009** | 0.954 ± 0.021 |
| Muon | 0.075 ± 0.004 | 0.174 ± 0.006 | 0.675 ± 0.007 | **0.976 ± 0.006** |
| Adam | 0.046 ± 0.002 | 0.104 ± 0.007 | 0.522 ± 0.019 | 0.264 ± 0.048 |
| Muon on QK only | 0.045 ± 0.002 | 0.091 ± 0.012 | 0.474 ± 0.017 | 0.286 ± 0.039 |

First-token accuracy on the rarest frequency group (group 12: 2,048 people, each seen once per epoch), mean ± standard deviation over 3 seeds. Small model (3.15M non-embedding parameters), 4,096 people, batch 64; Adam learning rate 5e-4, Muon 0.002, chosen by final answer loss. "Muon on VO + FFN only" and "Muon on QK only" use Muon for those weight matrices and Adam for all others. Rows are sorted by accuracy at step 10,000; the highest value in each column is in bold. The last column is from Wang et al. (2026): group 15 of 2^15 people, 160M model. Its values are not directly comparable with ours, but the grouping is: Muon on VO + FFN performs like full Muon, and Muon on QK performs like Adam. At step 10,000, every Muon seed is above every Adam seed.
