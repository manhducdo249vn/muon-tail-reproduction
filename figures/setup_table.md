| Setting | Paper (Wang et al., 2026) | Ours |
| --- | --- | --- |
| People | 32,768 (2^15) | 4,096 (2^12) |
| Frequency groups | 16 | 13 |
| Rarest group | 16,384 people | 2,048 people |
| A rare person per epoch | 6 QA pairs | same |
| Attribute pools | 400 first names, 1,000 surnames, 300 universities, 100 majors, 300 employers | same |
| Model | NanoGPT, 160M | GPT, 4 layers, 4.5M |
| Training steps | 10,000 | same |
| Batch size | not reported | 64 |
| Learning rate | not reported | Adam 5e-4, Muon 0.002 |
| Schedule | not reported | warmup, constant, linear decay |
| Adam | not reported | betas (0.8, 0.95), no weight decay |
| Muon | not reported | momentum 0.95, 5 Newton-Schulz steps |
| Tokenizer | not reported | word level |
| Loss | not reported | answer tokens only |
| Metric | first-token accuracy | same |
| Seeds | not reported | 3 |
| Hardware | not reported | 2 T4 GPUs (Kaggle) |

Settings of the biography-QA experiment in Wang et al. (2026) and in our reproduction. "Not reported": not given in the paper for this task; "same": as in the paper.
