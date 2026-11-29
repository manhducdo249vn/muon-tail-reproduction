| Component | Configuration | Entropy ↑ | Effective rank ↑ | Top-10 energy ↓ | Q75/Q25 ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| VO | Muon on VO + FFN only | **0.917 ± 0.000** | **161.7 ± 0.2** | **0.125 ± 0.001** | **9.42 ± 0.03** |
|  | Muon | 0.915 ± 0.000 | 160.2 ± 0.2 | 0.128 ± 0.000 | 9.73 ± 0.04 |
|  | Adam | 0.849 ± 0.001 | 111.2 ± 0.8 | 0.206 ± 0.002 | 29.85 ± 0.18 |
|  | Muon on QK only | 0.837 ± 0.001 | 104.0 ± 0.4 | 0.227 ± 0.002 | 31.82 ± 0.19 |
| FFN | Muon on VO + FFN only | **0.972 ± 0.000** | **219.1 ± 0.1** | **0.091 ± 0.000** | **2.61 ± 0.01** |
|  | Muon | 0.972 ± 0.000 | 218.8 ± 0.1 | 0.092 ± 0.000 | 2.61 ± 0.00 |
|  | Adam | 0.907 ± 0.000 | 156.3 ± 0.2 | 0.184 ± 0.001 | 5.58 ± 0.11 |
|  | Muon on QK only | 0.906 ± 0.001 | 155.2 ± 0.6 | 0.188 ± 0.002 | 5.54 ± 0.15 |
| QK | Muon on VO + FFN only | 0.783 ± 0.001 | 77.3 ± 0.5 | 0.400 ± 0.003 | 16.18 ± 0.09 |
|  | Muon | **0.905 ± 0.000** | **151.2 ± 0.0** | 0.151 ± 0.001 | **10.57 ± 0.03** |
|  | Adam | 0.779 ± 0.000 | 75.7 ± 0.2 | 0.389 ± 0.001 | 16.66 ± 0.04 |
|  | Muon on QK only | 0.904 ± 0.000 | 150.0 ± 0.1 | **0.150 ± 0.001** | 11.07 ± 0.06 |

Spectral statistics of the trained weight matrices at step 10,000 (small model), averaged over the layers and over the two matrices of each component (VO: W_V and W_O; FFN: W_in and W_out; QK: W_Q and W_K); mean ± standard deviation over 3 seeds. Higher entropy and effective rank, and lower top-10 energy and Q75/Q25, mean a more even (isotropic) spectrum; the best value in each column of each block is in bold. Every matrix trained by Muon has a more even spectrum than the same matrix trained by Adam, in every seed, and the effect follows the optimizer of each matrix: with Muon on QK only, VO and FFN look like Adam; with Muon on VO + FFN only, QK looks like Adam. The same holds for the learned part W − W0. Only the change in VO and FFN comes with better recall of rare facts.
