"""Spectral analysis of trained weights (Wang et al., Section 4.2, Figure 2), on our checkpoints.

    python spectral.py ~/Downloads/runs-2 results/2026-11-29-spectral

For every checkpoint and every hidden matrix (Q, K, V, O, W_in, W_out in each layer) it computes,
with q_i = s_i^2 / sum_j s_j^2 over the singular values s_i:
  entropy   normalised SVD entropy  -sum q_i log q_i / log n
  erank     effective rank          exp(-sum q_i log q_i)
  top10     top-10 energy fraction  sum of the 10 largest q_i
  q75_q25   ratio of the 75th to the 25th percentile of s_i^2
on the weights W (the paper's measure) and on the learned part dW = W - W0. W0 is rebuilt from
the run's seed exactly as train() builds it; the <pad> embedding, which never gets a gradient,
checks that the rebuild matches (to one fp16 rounding step).

Predictions written before computing:
  1. VO and FFN at step 10,000: Muon has higher entropy and erank, lower top10 and q75_q25, in all seeds.
  2. The property follows the optimizer of each matrix: with Muon on QK only, VO and FFN look like
     Adam; with Muon on VO + FFN only, they look like Muon.
"""
import json
import re
import sys
from pathlib import Path

import torch

from muontail import GPT, ModelConfig

COMPONENTS = {"qk": ("attn.q.weight", "attn.k.weight"), "vo": ("attn.v.weight", "attn.o.weight"),
              "ffn": ("mlp.fc_in.weight", "mlp.fc_out.weight")}
METRICS = ("entropy", "erank", "top10", "q75_q25")


def metrics(W):
    s2 = torch.linalg.svdvals(W.double()) ** 2
    q = s2 / s2.sum()
    h = -(q * torch.log(q.clamp_min(1e-300))).sum()
    return {"entropy": (h / torch.log(torch.tensor(float(len(q))))).item(), "erank": torch.exp(h).item(),
            "top10": q.sort(descending=True).values[:10].sum().item(),
            "q75_q25": (torch.quantile(s2, 0.75) / torch.quantile(s2, 0.25)).item()}


def init_weights(cfg, seed):
    torch.manual_seed(seed)            # train() seeds, builds the data (own RNG), then builds the model
    return {k: v.float() for k, v in GPT(ModelConfig(**cfg)).state_dict().items()}


def main(runs_dir, out_dir):
    runs_dir, out_dir = Path(runs_dir).expanduser(), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, checked = [], set()
    for ck_path in sorted(runs_dir.glob("*/ckpt_step*.pt")):
        run = ck_path.parent.name
        m = re.match(r"(adam|muon|muon-vo\+ffn|muon-qk)_.*_s(\d+)(_(\d+)steps)?$", run)
        if not m:
            continue
        config, seed = m.group(1), int(m.group(2))
        length = int(m.group(4)) if m.group(4) else 10000
        ck = torch.load(ck_path, map_location="cpu")
        W = {k: v.float() for k, v in ck["model"].items()}
        W0 = init_weights(ck["model_config"], seed)
        if run not in checked:         # <pad> row never changes: the rebuilt init must match it
            pad_now, pad_init = W["tok_emb.weight"][0], W0["tok_emb.weight"][0].half().float()
            # Exact on our runs; a different CPU can round one value to the neighbouring fp16 number.
            assert torch.allclose(pad_now, pad_init, rtol=1e-3, atol=1e-6), f"W0 rebuild does not match {run}"
            checked.add(run)
        for name in W:
            for comp, suffixes in COMPONENTS.items():
                if name.endswith(suffixes):
                    layer = int(name.split(".")[1])
                    for target, mat in (("W", W[name]), ("dW", W[name] - W0[name])):
                        rows.append({"config": config, "seed": seed, "run_length": length, "step": ck["step"],
                                     "component": comp, "matrix": name.split(".")[-2], "layer": layer,
                                     "target": target, **metrics(mat)})
        print(f"{run:40s} step {ck['step']:6d}  done")
    (out_dir / "spectral_rows.json").write_text(json.dumps(rows))
    print(f"{len(rows)} rows -> {out_dir / 'spectral_rows.json'}  (W0 rebuild checked on {len(checked)} runs)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
