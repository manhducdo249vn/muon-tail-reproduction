| Setting | Paper (Wang et al., 2026) | Ours |
| --- | --- | --- |
| People (classes) | 32,768 (2^15) | 4,096 (2^12) |
| Frequency groups | 16 (groups 0-15) | 13 (groups 0-12) |
| Rarest group | group 15: 16,384 people | group 12: 2,048 people |
| A rare person in the data | 6 QA pairs, once per epoch | same |
| Most frequent vs rarest person | 32,768 : 1 | 4,096 : 1 |
| Attribute pools | 400 first names, 1,000 surnames, 300 universities, 100 majors, 300 employers | same, plus 200 cities (our choice) |
| Model | NanoGPT, 160M parameters (12 layers*) | GPT-style, 4 layers, width 256: 4.5M parameters (3.15M without embeddings) |
| Q and K normalization | RMSNorm* | same |
| Tokenizer | not reported | word level, built from the data |
| Loss | not reported | answer tokens only |
| Training steps | 10,000 | 10,000 |
| Batch size | not reported | 64 (about 3.7 epochs by step 10,000) |
| Learning rates | not reported for this task; FineWeb runs: grid search from 2e-4 to 1e-1* | Adam 5e-4, Muon 0.002 (lowest answer loss), fixed for the ablation |
| Schedule | not reported | warmup 200 steps, constant, linear decay over the last 20% |
| Adam | betas (0.8, 0.95), no weight decay* | same |
| Muon | momentum 0.95, no Nesterov, no weight decay* | same; 5 Newton-Schulz steps in fp32 |
| Metric | first-token accuracy per group | same; exact match also logged |
| Seeds | not reported for this task (10 for the spectral analysis, Fig. 2) | 3 |
| Hardware | 8 A100 GPUs, 80 GB* | 2 T4 GPUs, 16 GB (Kaggle, free) |

Setup of the biography-QA experiment in Wang et al. (2026) and in our reproduction. "Same" means we followed the paper; "not reported" means we did not find the value in the paper; * marks settings the paper gives for its FineWeb experiments (Appendices B.1 and C.1, Table 2), which we assume also hold for this task. Our data has 8 times fewer people and is less skewed (4,096 : 1 instead of 32,768 : 1), and our model is about 35 times smaller. Because the paper does not report its batch size, we do not know how many times its model had seen each rare person by step 10,000, so accuracies at the same step are not directly comparable; the ranking of the configurations is.
