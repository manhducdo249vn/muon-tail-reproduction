"""Ask two trained models the same questions about one person.

    python ask.py ADAM_CKPT MUON_CKPT                 # a random person from the rarest group
    python ask.py ADAM_CKPT MUON_CKPT --group 0       # the most frequent person
    python ask.py ADAM_CKPT MUON_CKPT --name "Fioshezeax Mivi Shosam"

The data is rebuilt from the checkpoint's m and data_seed, so the vocabulary
and the people match training exactly.
"""
import argparse
import random

import torch

from muontail import ATTRS, QUESTIONS, GPT, ModelConfig, Tokenizer, make_people


def load(path):
    ck = torch.load(path, map_location="cpu")
    model = GPT(ModelConfig(**ck["model_config"]))
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    return model.eval(), ck


@torch.no_grad()
def answer(model, tok, question, max_new=8):
    ids = [tok.bos] + tok.encode(question) + tok.encode("Answer :")
    out = []
    for _ in range(max_new):
        x = torch.tensor([ids + out])
        nxt = model(x)[0, -1].argmax().item()
        if nxt == tok.eos:
            break
        out.append(nxt)
    return tok.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adam")
    ap.add_argument("muon")
    ap.add_argument("--group", type=int, default=None, help="frequency group (default: rarest)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    adam, ck = load(a.adam)
    muon, ck2 = load(a.muon)
    assert (ck["m"], ck["data_seed"]) == (ck2["m"], ck2["data_seed"]), "checkpoints use different data"
    data = make_people(ck["m"], ck["data_seed"])
    tok = Tokenizer(data)

    if a.name:
        pid = next(i for i, p in enumerate(data.people) if p["name"] == a.name)
    else:
        g = data.m if a.group is None else a.group
        pid = random.Random(a.seed).choice([i for i, gg in enumerate(data.group) if gg == g])
    p = data.people[pid]
    g = data.group[pid]
    print(f"{p['name']}  (group {g}: seen {data.copies[pid]} time(s) per epoch)\n")
    score = {"Adam": 0, "Muon": 0}
    for attr in ATTRS:
        q = QUESTIONS[attr].format(name=p["name"])
        truth = p[attr]
        print(q)
        print(f"  truth: {truth}")
        for label, model in (("Adam", adam), ("Muon", muon)):
            ans = answer(model, tok, q)
            ok = ans == truth
            score[label] += ok
            print(f"  {label}:  {ans:32s} {'right' if ok else 'wrong'}")
        print()
    print(f"Exact answers: Adam {score['Adam']}/6, Muon {score['Muon']}/6")


if __name__ == "__main__":
    main()
