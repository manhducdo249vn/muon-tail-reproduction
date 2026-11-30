| Component | Configuration | Entropy ↑ | Effective rank ↑ | Top-10 energy ↓ | Q75/Q25 ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| VO | Muon on VO + FFN only | **0.917 ± 0.000** | **234.0 ± 0.1** | **0.093 ± 0.000** | **10.36 ± 0.01** |
|  | Muon | 0.915 ± 0.000 | 231.9 ± 0.2 | 0.095 ± 0.000 | 10.66 ± 0.04 |
|  | Adam | 0.826 ± 0.003 | 137.2 ± 2.5 | 0.205 ± 0.004 | 26.27 ± 0.39 |
|  | Muon on QK only | 0.807 ± 0.003 | 122.2 ± 2.0 | 0.238 ± 0.003 | 26.86 ± 0.19 |
| FFN | Muon on VO + FFN only | **0.973 ± 0.000** | **327.9 ± 0.2** | **0.063 ± 0.000** | **2.62 ± 0.00** |
|  | Muon | 0.973 ± 0.000 | 327.5 ± 0.2 | 0.063 ± 0.000 | 2.64 ± 0.01 |
|  | Adam | 0.896 ± 0.001 | 213.8 ± 0.5 | 0.164 ± 0.002 | 4.17 ± 0.03 |
|  | Muon on QK only | 0.894 ± 0.001 | 212.0 ± 0.8 | 0.168 ± 0.001 | 4.19 ± 0.02 |
| QK | Muon on VO + FFN only | 0.778 ± 0.003 | 102.6 ± 1.9 | 0.363 ± 0.007 | 14.97 ± 0.18 |
|  | Muon | **0.912 ± 0.000** | **227.3 ± 0.1** | **0.103 ± 0.000** | **10.69 ± 0.05** |
|  | Adam | 0.770 ± 0.003 | 99.0 ± 1.7 | 0.350 ± 0.008 | 14.57 ± 0.16 |
|  | Muon on QK only | 0.909 ± 0.000 | 222.9 ± 0.4 | 0.105 ± 0.000 | 11.43 ± 0.11 |

Spectral statistics of the trained weight matrices at step 10,000 (base model), averaged over the layers and over the two matrices of each component (VO: W_V and W_O; FFN: W_in and W_out; QK: W_Q and W_K); mean ± standard deviation over 3 seeds. Higher entropy and effective rank, and lower top-10 energy and Q75/Q25, mean a more even (isotropic) spectrum; the best value in each column of each block is in bold. Every matrix trained by Muon has a more even spectrum than the same matrix trained by Adam, in every seed, and the effect follows the optimizer of each matrix: with Muon on QK only, VO and FFN look like Adam; with Muon on VO + FFN only, QK looks like Adam. The same holds for the learned part W − W0. Only the change in VO and FFN comes with better recall of rare facts.
