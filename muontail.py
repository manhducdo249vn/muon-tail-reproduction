"""Small-scale reproduction of the biography-QA experiment in
Wang et al., "Muon Outperforms Adam in Tail-End Associative Memory Learning"
(ICLR 2026, arXiv:2509.26030), Section 4.3.

One file so the Kaggle notebook can write it with %%writefile.

    python muontail.py selftest
    python muontail.py train --opt muon --steps 2000 --out outputs/try
    python muontail.py train --opt muon --muon-on vo,ffn ...

What follows the paper:
  * data: synthetic people with 7 attributes, 6 QA pairs each; m frequency
    groups with N_0 = 1, N_g = 2^(g-1) people and S_g = 2^(m-g) copies;
  * metric: first-token accuracy (FTA) of the answer, per frequency group,
    measured on the training QA pairs (a pure memory task);
  * optimizers: weight decay and Nesterov off for both; Adam betas (0.8, 0.95);
    Muon momentum 0.95, 5 Newton-Schulz steps with Keller Jordan's coefficients;
    embeddings, output head and norm gains always use Adam;
  * model: NanoGPT-style decoder with separate Q, K, V, O and RMSNorm on Q and K.

What we chose because the paper does not say (or the scale forces it):
  * m = 12 (4,096 people) instead of 15; the rarest group still has 6 samples per person;
  * a word-level tokenizer over the synthetic vocabulary;
  * loss on answer tokens only; one question template per attribute;
  * model width/depth, batch size, schedule (linear warmup, constant, linear decay);
  * Newton-Schulz in fp32 (the T4 has no native bf16);
  * exact match (every answer token right) reported next to FTA.
"""
import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Data: synthetic biographies -> QA pairs with heavy-tailed frequencies
# ---------------------------------------------------------------------------

ATTRS = ["birth_date", "birth_city", "university", "major", "employer", "work_city"]
QUESTIONS = {
    "birth_date": "What is the birth date of {name} ?",
    "birth_city": "Where was {name} born ?",
    "university": "Which university did {name} attend ?",
    "major": "What did {name} study ?",
    "employer": "Which company did {name} work for ?",
    "work_city": "Where did {name} work ?",
}
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
COMPANY_SUFFIX = ["Labs", "Systems", "Group", "Works", "Industries", "Partners"]


def _word_pool(rng, n, syllables=(2, 3), banned=()):
    """n distinct pronounceable capitalised words."""
    onsets = ["b", "br", "c", "ch", "d", "dr", "f", "g", "gr", "h", "j", "k", "l", "m",
              "n", "p", "pr", "r", "s", "sh", "st", "t", "th", "tr", "v", "w", "z"]
    vowels = ["a", "e", "i", "o", "u", "ai", "ea", "io", "ou"]
    codas = ["", "", "n", "r", "l", "s", "th", "m", "x", "nd"]
    out, seen = [], set(banned)
    while len(out) < n:
        k = rng.choice(syllables)
        w = "".join(rng.choice(onsets) + rng.choice(vowels) for _ in range(k)) + rng.choice(codas)
        w = w.capitalize()
        if w not in seen and 4 <= len(w) <= 12:
            seen.add(w)
            out.append(w)
    return out


@dataclass
class BioData:
    people: list          # list of dicts: name + 6 attributes (answer strings)
    group: list           # frequency group of each person
    copies: list          # S_g for each person
    m: int


def make_people(m=12, seed=0, n_first=400, n_last=1000, n_univ=300, n_major=100,
                n_comp=300, n_city=200):
    """Pools follow the paper's sizes (400 first names, 1000 surnames, 300 universities,
    100 majors, 300 employers); 200 cities is our choice. Each company sits in one
    city, so work_city is determined by the employer, as in Allen-Zhu & Li."""
    rng = random.Random(seed)
    used = set()
    first = _word_pool(rng, n_first, banned=used); used |= set(first)
    last = _word_pool(rng, n_last, (2, 3), banned=used); used |= set(last)
    univ = _word_pool(rng, n_univ, banned=used); used |= set(univ)
    major = _word_pool(rng, n_major, banned=used); used |= set(major)
    comp = _word_pool(rng, n_comp, banned=used); used |= set(comp)
    city = _word_pool(rng, n_city, banned=used); used |= set(city)
    comp_names = [f"{c} {rng.choice(COMPANY_SUFFIX)}" for c in comp]
    comp_city = [rng.choice(city) for _ in comp]

    n_people = 2 ** m
    names, people = set(), []
    while len(people) < n_people:
        name = f"{rng.choice(first)} {rng.choice(first)} {rng.choice(last)}"
        if name in names:
            continue
        names.add(name)
        ci = rng.randrange(n_comp)
        people.append({
            "name": name,
            "birth_date": f"{rng.choice(MONTHS)} {rng.randint(1, 28):02d} , {rng.randint(1900, 2099)}",
            "birth_city": rng.choice(city),
            "university": f"{rng.choice(univ)} University",
            "major": f"{rng.choice(major)} studies",
            "employer": comp_names[ci],
            "work_city": comp_city[ci],
        })
    # Groups: N_0 = 1, N_g = 2^(g-1) for g = 1..m; S_g = 2^(m-g).
    order = list(range(n_people))
    rng.shuffle(order)
    group = [0] * n_people
    pos = 1
    group[order[0]] = 0
    for g in range(1, m + 1):
        for i in order[pos:pos + 2 ** (g - 1)]:
            group[i] = g
        pos += 2 ** (g - 1)
    copies = [2 ** (m - g) for g in group]
    return BioData(people, group, copies, m)


class Tokenizer:
    SPECIAL = ["<pad>", "<bos>", "<eos>"]

    def __init__(self, data: BioData):
        words = set()
        for p in data.people:
            for a in ATTRS:
                words.update(QUESTIONS[a].format(name=p["name"]).split())
                words.update(p[a].split())
        words.update(["Answer", ":"])
        self.itos = self.SPECIAL + sorted(words)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad, self.bos, self.eos = 0, 1, 2

    def encode(self, text):
        return [self.stoi[w] for w in text.split()]

    def decode(self, ids):
        return " ".join(self.itos[i] for i in ids if i > 2)

    def __len__(self):
        return len(self.itos)


def build_qa(data: BioData, tok: Tokenizer):
    """One row per (person, attribute): token ids, index where the answer starts,
    answer length (without <eos>), group. Returns tensors padded to the max length."""
    rows = []
    for pid, p in enumerate(data.people):
        for a in ATTRS:
            q = [tok.bos] + tok.encode(QUESTIONS[a].format(name=p["name"])) + tok.encode("Answer :")
            ans = tok.encode(p[a])
            rows.append((q + ans + [tok.eos], len(q), len(ans), pid))
    T = max(len(r[0]) for r in rows)
    ids = torch.full((len(rows), T), tok.pad, dtype=torch.long)
    ans_start = torch.empty(len(rows), dtype=torch.long)
    ans_len = torch.empty(len(rows), dtype=torch.long)
    person = torch.empty(len(rows), dtype=torch.long)
    for i, (seq, s, n, pid) in enumerate(rows):
        ids[i, :len(seq)] = torch.tensor(seq)
        ans_start[i], ans_len[i], person[i] = s, n, pid
    group = torch.tensor(data.group)[person]
    copies = torch.tensor(data.copies)[person]
    return {"ids": ids, "ans_start": ans_start, "ans_len": ans_len,
            "person": person, "group": group, "copies": copies}


def answer_mask(qa):
    """Targets are ids shifted left; mask selects positions whose *target* is an
    answer token or the closing <eos>."""
    N, T = qa["ids"].shape
    pos = torch.arange(T - 1).unsqueeze(0)
    start = qa["ans_start"].unsqueeze(1) - 1           # position predicting the first answer token
    end = start + qa["ans_len"].unsqueeze(1) + 1       # include <eos>
    return (pos >= start) & (pos < end)


class EpochSampler:
    """Training multiset: each QA row repeated S_g times, reshuffled every epoch."""

    def __init__(self, copies, batch, seed):
        self.index = torch.repeat_interleave(torch.arange(len(copies)), copies)
        self.batch, self.g = batch, torch.Generator().manual_seed(seed)
        self.perm, self.pos, self.epoch = None, 0, 0
        self._reshuffle()

    def _reshuffle(self):
        self.perm = self.index[torch.randperm(len(self.index), generator=self.g)]
        self.pos = 0

    def next(self):
        if self.pos + self.batch > len(self.perm):
            self.epoch += 1
            self._reshuffle()
        b = self.perm[self.pos:self.pos + self.batch]
        self.pos += self.batch
        return b

    def __len__(self):
        return len(self.index)


# ---------------------------------------------------------------------------
# Model: NanoGPT-style decoder, separate Q/K/V/O so each can get its own optimizer
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Attention(nn.Module):
    def __init__(self, d, n_head, qk_norm=True):
        super().__init__()
        self.h, self.hd = n_head, d // n_head
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.hd) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.hd) if qk_norm else nn.Identity()

    def forward(self, x, stats=None):
        B, T, D = x.shape
        q = self.q_norm(self.q(x).view(B, T, self.h, self.hd).transpose(1, 2))
        k = self.k_norm(self.k(x).view(B, T, self.h, self.hd).transpose(1, 2))
        v = self.v(x).view(B, T, self.h, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        att = att.masked_fill(~mask, float("-inf"))
        if stats is not None:     # largest pre-softmax logit per head (Kimi K2's S_max)
            stats.append(att.masked_fill(~mask, float("-inf")).amax(dim=(0, 2, 3)).float())
        y = F.softmax(att.float(), dim=-1).to(v.dtype) @ v
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc_in = nn.Linear(d, 4 * d, bias=False)
        self.fc_out = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        return self.fc_out(F.gelu(self.fc_in(x)))


class Block(nn.Module):
    def __init__(self, d, n_head, qk_norm):
        super().__init__()
        self.ln1, self.attn = RMSNorm(d), Attention(d, n_head, qk_norm)
        self.ln2, self.mlp = RMSNorm(d), MLP(d)

    def forward(self, x, stats=None):
        x = x + self.attn(self.ln1(x), stats)
        return x + self.mlp(self.ln2(x))


@dataclass
class ModelConfig:
    vocab: int = 0
    seq_len: int = 32
    d: int = 256
    n_layer: int = 4
    n_head: int = 4
    qk_norm: bool = True


SIZES = {"tiny": dict(d=128, n_layer=2, n_head=4),
         "small": dict(d=256, n_layer=4, n_head=4),
         "base": dict(d=384, n_layer=6, n_head=6)}


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab, cfg.d)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d)
        self.blocks = nn.ModuleList(Block(cfg.d, cfg.n_head, cfg.qk_norm) for _ in range(cfg.n_layer))
        self.ln_f = RMSNorm(cfg.d)
        self.lm_head = nn.Linear(cfg.d, cfg.vocab, bias=False)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * cfg.n_layer) if name.endswith(("o.weight", "fc_out.weight")) else 0.02
                nn.init.normal_(p, std=std)

    def forward(self, ids, stats=None):
        T = ids.shape[1]
        x = self.tok_emb(ids) + self.pos_emb(torch.arange(T, device=ids.device))
        for blk in self.blocks:
            x = blk(x, stats)
        return self.lm_head(self.ln_f(x))

    def n_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel() + self.pos_emb.weight.numel() + self.lm_head.weight.numel()
        return n


def component(name):
    """Which group a parameter belongs to for the optimizer ablation."""
    if name.endswith(("attn.q.weight", "attn.k.weight")):
        return "qk"
    if name.endswith(("attn.v.weight", "attn.o.weight")):
        return "vo"
    if name.endswith(("mlp.fc_in.weight", "mlp.fc_out.weight")):
        return "ffn"
    return "other"   # embeddings, lm_head, norm gains: always Adam


# ---------------------------------------------------------------------------
# Muon
# ---------------------------------------------------------------------------

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(G, steps=5, eps=1e-7):
    """Approximate orthogonal factor U V^T of G (Keller Jordan's quintic iteration).
    G may be one matrix or a stack (..., A, B); each matrix is normalised on its own.
    Runs in fp32: the T4 has no native bf16, and the matrices here are small."""
    a, b, c = NS_COEFFS
    X = G.float()
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tall else X


class Muon(torch.optim.Optimizer):
    """Muon for 2-D hidden weights. Matches torch.optim.Muon with
    adjust_lr_fn="original" (update scaled by sqrt(max(1, rows/cols))),
    except that Newton-Schulz runs in fp32. Wang et al. turn off weight decay
    and Nesterov, which are the defaults here."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=False, ns_steps=5, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      ns_steps=ns_steps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for gr in self.param_groups:
            by_shape = {}
            for p in gr["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(gr["momentum"]).add_(g)
                d = g.add(buf, alpha=gr["momentum"]) if gr["nesterov"] else buf
                by_shape.setdefault(tuple(p.shape), []).append((p, d))
            # One batched Newton-Schulz per shape: same maths, far fewer kernel launches.
            for shape, items in by_shape.items():
                O = newton_schulz(torch.stack([d for _, d in items]), gr["ns_steps"])
                scale = max(1.0, shape[0] / shape[1]) ** 0.5
                for (p, _), o in zip(items, O):
                    if gr["weight_decay"]:
                        p.mul_(1 - gr["lr"] * gr["weight_decay"])
                    p.add_(o.to(p.dtype), alpha=-gr["lr"] * scale)


def build_optimizers(model, muon_on, lr_adam, lr_muon, betas=(0.8, 0.95)):
    """muon_on: set of components in {"qk", "vo", "ffn"} that use Muon; the rest use Adam."""
    muon_params, adam_params, assign = [], [], {}
    for name, p in model.named_parameters():
        comp = component(name)
        if comp in muon_on:
            muon_params.append(p); assign[name] = "muon"
        else:
            adam_params.append(p); assign[name] = "adam"
    opts = [torch.optim.Adam(adam_params, lr=lr_adam, betas=betas, eps=1e-10, weight_decay=0.0)]
    if muon_params:
        opts.append(Muon(muon_params, lr=lr_muon))
    return opts, assign


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

@dataclass
class RunConfig:
    name: str = "run"
    opt: str = "muon"                 # "muon" (Muon on muon_on, Adam elsewhere) or "adam"
    muon_on: str = "qk,vo,ffn"
    lr_adam: float = 2e-3
    lr_muon: float = 0.02
    steps: int = 10000
    batch: int = 64
    warmup: int = 200
    decay_frac: float = 0.2           # linear decay to 0 over the last 20% of steps
    size: str = "small"
    m: int = 12
    data_seed: int = 0
    seed: int = 0
    eval_every: int = 500
    ckpt_steps: str = "2000,5000,10000"
    out: str = "outputs/runs"
    amp: bool = False                 # fp16 autocast on CUDA; fp32 by default
    device: str = ""
    extra: dict = field(default_factory=dict)


def lr_factor(step, cfg):
    if step < cfg.warmup:
        return (step + 1) / cfg.warmup
    start = int(cfg.steps * (1 - cfg.decay_frac))
    if step < start:
        return 1.0
    return max(0.0, (cfg.steps - step) / max(1, cfg.steps - start))


@torch.no_grad()
def evaluate(model, qa, mask, device, m, batch=1024, amp=False):
    """FTA and exact match on every unique QA pair, per frequency group.
    Teacher-forced argmax: exact match is equivalent to greedy decoding being right."""
    model.eval()
    ids_all, N = qa["ids"], qa["ids"].shape[0]
    fta = torch.zeros(N, dtype=torch.bool)
    em = torch.zeros(N, dtype=torch.bool)
    loss_sum, tok_count = 0.0, 0
    for i in range(0, N, batch):
        ids = ids_all[i:i + batch].to(device)
        mk = mask[i:i + batch].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(ids[:, :-1]).float()
        tgt = ids[:, 1:]
        pred = logits.argmax(-1)
        right = (pred == tgt) | ~mk
        em[i:i + batch] = right.all(1).cpu()
        first = (qa["ans_start"][i:i + batch] - 1).to(device)
        fta[i:i + batch] = (pred.gather(1, first[:, None]) == tgt.gather(1, first[:, None])).squeeze(1).cpu()
        ce = F.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
        loss_sum += (ce * mk).sum().item()
        tok_count += mk.sum().item()
    g = qa["group"]
    per_group = {}
    for k in range(m + 1):
        sel = g == k
        per_group[k] = {"fta": fta[sel].float().mean().item(), "em": em[sel].float().mean().item(),
                        "n_people": int(sel.sum().item() // len(ATTRS))}
    stats = []
    model(ids_all[:256].to(device)[:, :-1], stats)
    model.train()
    return {"loss": loss_sum / tok_count, "fta": fta.float().mean().item(), "em": em.float().mean().item(),
            "groups": per_group, "max_logit": [s.max().item() for s in stats],
            "max_logit_per_head": [s.tolist() for s in stats]}


def pick_device(pref=""):
    pref = pref or os.environ.get("MUONTAIL_DEVICE", "")
    if pref:
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prepare(cfg: RunConfig):
    data = make_people(cfg.m, cfg.data_seed)
    tok = Tokenizer(data)
    qa = build_qa(data, tok)
    return data, tok, qa


def train(cfg: RunConfig, prepared=None, log=print):
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    data, tok, qa = prepared or prepare(cfg)
    mask = answer_mask(qa)
    mcfg = ModelConfig(vocab=len(tok), seq_len=qa["ids"].shape[1], **SIZES[cfg.size])
    model = GPT(mcfg).to(device)
    muon_on = set() if cfg.opt == "adam" else {c for c in cfg.muon_on.split(",") if c}
    opts, assign = build_optimizers(model, muon_on, cfg.lr_adam, cfg.lr_muon)
    base_lrs = [[g["lr"] for g in o.param_groups] for o in opts]
    amp = cfg.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    sampler = EpochSampler(qa["copies"], cfg.batch, cfg.seed)
    ckpt_steps = {int(s) for s in cfg.ckpt_steps.split(",") if s}

    run_dir = os.path.join(cfg.out, cfg.name)
    os.makedirs(run_dir, exist_ok=True)
    meta = {"config": asdict(cfg), "model": asdict(mcfg), "device": device,
            "non_embedding_params": model.n_params(), "total_params": model.n_params(False),
            "n_qa_unique": int(qa["ids"].shape[0]), "n_train_rows": len(sampler),
            "vocab": len(tok), "muon_params": sorted(n for n, v in assign.items() if v == "muon")}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(meta, f, indent=1)
    logf = open(os.path.join(run_dir, "log.jsonl"), "w")
    log(f"[{cfg.name}] {device} | {model.n_params()/1e6:.2f}M non-emb params | "
        f"{len(sampler):,} training rows/epoch | Muon on: {sorted(muon_on) or 'nothing'}")

    def do_eval(step, train_loss, t0):
        ev = evaluate(model, qa, mask, device, cfg.m, amp=amp)
        rec = {"step": step, "epoch": sampler.epoch, "train_loss": train_loss,
               "elapsed_s": round(time.time() - t0, 1), **ev}
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        tail = ev["groups"][cfg.m]["fta"]
        mid = ev["groups"][max(0, cfg.m - 2)]["fta"]
        log(f"[{cfg.name}] step {step:6d} ep {sampler.epoch:2d} | train {train_loss:.4f} | "
            f"answer loss {ev['loss']:.4f} | FTA all {ev['fta']:.3f}  group{cfg.m - 2} {mid:.3f}  "
            f"group{cfg.m} (rarest) {tail:.3f} | max logit {max(ev['max_logit']):.1f} | {rec['elapsed_s']:.0f}s")
        return rec

    model.train()
    t0, running, last = time.time(), 0.0, None
    for step in range(cfg.steps):
        f = lr_factor(step, cfg)
        for o, lrs in zip(opts, base_lrs):
            for g, lr in zip(o.param_groups, lrs):
                g["lr"] = lr * f
        idx = sampler.next()
        ids = qa["ids"][idx].to(device, non_blocking=True)
        mk = mask[idx].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(ids[:, :-1])
        ce = F.cross_entropy(logits.float().transpose(1, 2), ids[:, 1:], reduction="none")
        loss = (ce * mk).sum() / mk.sum()
        for o in opts:
            o.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        for o in opts:
            scaler.unscale_(o)       # Muon must see true gradients: its momentum mixes steps
        for o in opts:
            scaler.step(o)
        scaler.update()
        running = 0.98 * running + 0.02 * loss.item() if step else loss.item()
        if not math.isfinite(running):
            log(f"[{cfg.name}] loss is {running} at step {step}; stopping")
            break
        s = step + 1
        if s % cfg.eval_every == 0 or s == cfg.steps:
            last = do_eval(s, running, t0)
        if s in ckpt_steps or s == cfg.steps:
            # fp16 halves the download; plenty for spectra and for the QA demo (load with .float()).
            sd = {k: v.detach().half().cpu() for k, v in model.state_dict().items()}
            torch.save({"model": sd, "model_config": asdict(mcfg), "step": s,
                        "run": cfg.name, "data_seed": cfg.data_seed, "m": cfg.m},
                       os.path.join(run_dir, f"ckpt_step{s}.pt"))
    logf.close()
    summary = {"name": cfg.name, "final": last, "seconds": round(time.time() - t0, 1), **meta}
    if device == "cuda":
        summary["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


# ---------------------------------------------------------------------------
# Self-test: checks against results known in advance
# ---------------------------------------------------------------------------

def selftest(device=None, log=print):
    device = device or pick_device()
    torch.manual_seed(0)
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        log(f"  {'PASS' if cond else 'FAIL'}  {name}: {detail}")

    log("1. Newton-Schulz vs exact U V^T from an SVD")
    G = torch.randn(96, 384)
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    X = newton_schulz(G)
    sv = torch.linalg.svdvals(X)
    cos = (X * (U @ Vh)).sum() / (X.norm() * (U @ Vh).norm())
    check("singular values after 5 steps lie in Keller's band [0.6, 1.25]",
          sv.min() > 0.6 and sv.max() < 1.25, f"min {sv.min():.3f}, max {sv.max():.3f}")
    check("direction matches U V^T (cosine > 0.98)", cos > 0.98, f"cosine {cos:.4f}")
    check("tall input handled (transpose path)", newton_schulz(G.T).shape == G.T.shape, "shape ok")
    Gs = torch.randn(3, 64, 128)
    diff = (newton_schulz(Gs) - torch.stack([newton_schulz(g) for g in Gs])).abs().max().item()
    check("batched Newton-Schulz equals one-by-one", diff < 1e-5, f"max diff {diff:.1e}")

    log("2. Muon update size")
    for shape in [(256, 256), (1024, 256), (256, 1024)]:
        p = nn.Parameter(torch.zeros(shape))
        p.grad = torch.randn(shape)
        opt = Muon([p], lr=1.0, momentum=0.0)
        opt.step()
        rms = p.detach().pow(2).mean().sqrt().item()
        expect = max(1, shape[0] / shape[1]) ** 0.5 / max(shape) ** 0.5
        check(f"update RMS for {shape} close to sqrt(max(1,A/B))/sqrt(max(A,B)) = {expect:.4f}",
              abs(rms - expect) / expect < 0.25, f"got {rms:.4f}")

    log("3. Data: group sizes and copies follow the paper's construction")
    data = make_people(m=6, seed=0)
    counts = [data.group.count(g) for g in range(7)]
    check("people per group N_0=1, N_g=2^(g-1)", counts == [1, 1, 2, 4, 8, 16, 32], str(counts))
    check("copies S_g = 2^(m-g)", all(c == 2 ** (6 - g) for c, g in zip(data.copies, data.group)), "ok")
    check("names unique", len({p["name"] for p in data.people}) == 64, "64 unique")
    tok = Tokenizer(data)
    qa = build_qa(data, tok)
    mk = answer_mask(qa)
    r = 0
    tgt_first = qa["ids"][r, qa["ans_start"][r]]
    check("answer mask starts at the first answer token",
          mk[r].nonzero()[0].item() == qa["ans_start"][r].item() - 1, tok.itos[tgt_first])
    check("mask covers answer + <eos>", int(mk[r].sum()) == qa["ans_len"][r].item() + 1, "ok")
    log("     example: " + tok.decode(qa["ids"][r].tolist()))

    log("4. Optimizer assignment")
    model = GPT(ModelConfig(vocab=len(tok), seq_len=qa["ids"].shape[1], **SIZES["tiny"]))
    for muon_on, want in [({"qk", "vo", "ffn"}, 6 * 2), ({"vo", "ffn"}, 4 * 2), ({"qk"}, 2 * 2), (set(), 0)]:
        _, assign = build_optimizers(model, muon_on, 1e-3, 0.02)
        got = sum(v == "muon" for v in assign.values())
        check(f"Muon on {sorted(muon_on) or 'nothing'}: {want} matrices", got == want, f"{got}")
    _, assign = build_optimizers(model, {"qk", "vo", "ffn"}, 1e-3, 0.02)
    check("embeddings, head and norms stay on Adam",
          all(assign[n] == "adam" for n in assign if component(n) == "other"), "ok")

    log("5. Both optimizers can memorise a small batch")
    for opt, lrs in [("adam", (3e-3, 0.0)), ("muon", (3e-3, 0.02))]:
        torch.manual_seed(0)
        m = GPT(ModelConfig(vocab=len(tok), seq_len=qa["ids"].shape[1], **SIZES["tiny"])).to(device)
        opts, _ = build_optimizers(m, set() if opt == "adam" else {"qk", "vo", "ffn"}, *lrs)
        ids, mk_b = qa["ids"][:48].to(device), mk[:48].to(device)
        for _ in range(300):
            logits = m(ids[:, :-1])
            ce = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
            loss = (ce * mk_b).sum() / mk_b.sum()
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o in opts:
                o.step()
        check(f"{opt}: answer loss after 300 steps < 0.05", loss.item() < 0.05, f"{loss.item():.4f}")
    log("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    tr = sub.add_parser("train")
    for f_name, f_def in RunConfig.__dataclass_fields__.items():
        if f_name == "extra":
            continue
        d = f_def.default
        if isinstance(d, bool):
            tr.add_argument(f"--{f_name.replace('_', '-')}", action="store_true")
        else:
            tr.add_argument(f"--{f_name.replace('_', '-')}", type=type(d), default=d)
    args = ap.parse_args()
    if args.cmd == "selftest":
        raise SystemExit(0 if selftest() else 1)
    cfg = RunConfig(**{k: v for k, v in vars(args).items() if k != "cmd"})
    train(cfg)


if __name__ == "__main__":
    main()
