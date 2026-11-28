"""Export two checkpoints and the biography data for the in-browser QA demo.

    python qa-demo/export.py ~/Downloads/runs-2

Writes, next to this file:
  data.js           people, vocabulary, question templates, per-group accuracy of both models
  weights_adam.js   fp16 weights of the Adam model, base64
  weights_muon.js   fp16 weights of the Muon model, base64
  test_cases.json   Python greedy answers, to check that model.js gives the same ones
Both models: seed 0, step 10,000, from the second Kaggle run (Adam lr 5e-4, Muon lr 0.002).
"""
import base64
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from muontail import ATTRS, QUESTIONS, Tokenizer, make_people  # noqa: E402
from ask import answer, load  # noqa: E402

RUNS = {"adam": "adam_a0.0005_s0", "muon": "muon_a0.0005_m0.002_s0"}
STEP = 10000
LOGS = ROOT / "results" / "2026-11-28-run2" / "runs"


def pack(state):
    """All tensors in one fp16 buffer + an index of (offset in elements, shape)."""
    index, chunks, off = {}, [], 0
    for name, t in state.items():
        a = t.detach().cpu().numpy().astype(np.float16).ravel()
        index[name] = [off, list(t.shape)]
        chunks.append(a)
        off += a.size
    buf = np.concatenate(chunks).astype("<f2").tobytes()
    return index, base64.b64encode(buf).decode("ascii")


def main(ckpt_root):
    ckpt_root = Path(ckpt_root).expanduser()
    models, cks = {}, {}
    for k, run in RUNS.items():
        models[k], cks[k] = load(ckpt_root / run / f"ckpt_step{STEP}.pt")
        ck = torch.load(ckpt_root / run / f"ckpt_step{STEP}.pt", map_location="cpu")
        index, b64 = pack(ck["model"])
        (HERE / f"weights_{k}.js").write_text(
            f"window.QA_WEIGHTS = window.QA_WEIGHTS || {{}};\n"
            f"window.QA_WEIGHTS.{k} = {{index: {json.dumps(index)}, b64: \"{b64}\"}};\n")
    assert (cks["adam"]["m"], cks["adam"]["data_seed"]) == (cks["muon"]["m"], cks["muon"]["data_seed"])
    m, seed = cks["adam"]["m"], cks["adam"]["data_seed"]
    data = make_people(m, seed)
    tok = Tokenizer(data)

    evals = {}
    for k, run in RUNS.items():
        last = [json.loads(l) for l in open(LOGS / run / "log.jsonl")][-1]
        assert last["step"] == STEP
        evals[k] = {"fta": [last["groups"][str(g)]["fta"] for g in range(m + 1)],
                    "em": [last["groups"][str(g)]["em"] for g in range(m + 1)]}

    # Exact answers per person (out of 6) for each model. Teacher-forced exact match is the same
    # as the greedy answer being right, so these agree with what the page shows.
    from muontail import answer_mask, build_qa
    qa = build_qa(data, tok)
    mask = answer_mask(qa)
    scores = {}
    with torch.no_grad():
        for k, model in models.items():
            ok = []
            for i in range(0, len(qa["ids"]), 2048):
                ids, mk = qa["ids"][i:i + 2048], mask[i:i + 2048]
                pred = model(ids[:, :-1]).argmax(-1)
                ok.append(((pred == ids[:, 1:]) | ~mk).all(1))
            per_row = torch.cat(ok).long()
            scores[k] = torch.zeros(len(data.people), dtype=torch.long).index_add_(0, qa["person"], per_row).tolist()

    payload = {
        "scores": scores,
        "vocab": tok.itos, "pad": tok.pad, "bos": tok.bos, "eos": tok.eos,
        "attrs": ATTRS, "questions": [QUESTIONS[a] for a in ATTRS], "answer_prefix": "Answer :",
        "people": [[p["name"]] + [p[a] for a in ATTRS] for p in data.people],
        "group": data.group, "copies": data.copies, "m": m,
        "config": cks["adam"]["model_config"], "eval": evals,
        "meta": {"runs": RUNS, "step": STEP, "seed": 0, "adam_lr": 5e-4, "muon_lr": 0.002},
    }
    (HERE / "data.js").write_text("window.QA_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n")

    # Reference answers from Python for a few people in different groups.
    rng = random.Random(1)
    cases = []
    for g in (m, m, m - 2, 0):
        pid = rng.choice([i for i, gg in enumerate(data.group) if gg == g])
        for ai, a in enumerate(ATTRS):
            q = QUESTIONS[a].format(name=data.people[pid]["name"])
            cases.append({"pid": pid, "attr": ai, "adam": answer(models["adam"], tok, q),
                          "muon": answer(models["muon"], tok, q), "truth": data.people[pid][a]})
    (HERE / "test_cases.json").write_text(json.dumps(cases, indent=1))
    for f in ("data.js", "weights_adam.js", "weights_muon.js", "test_cases.json"):
        print(f"{f:18s} {(HERE / f).stat().st_size / 2**20:6.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
