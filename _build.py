"""Generate kaggle/bioqa_tail.ipynb from muontail.py and the cells below.

    python _build.py

The notebook writes muontail.py itself (%%writefile), so it needs no GitHub
token and no internet. Re-run this script after every change to muontail.py.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
SRC = (HERE / "muontail.py").read_text()

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
code = lambda s: {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": s.strip("\n").splitlines(True)}

cells = [
md(r"""
# Muon vs Adam on rare facts: biography QA

Small-scale reproduction of Section 4.3 of Wang et al.,
*Muon Outperforms Adam in Tail-End Associative Memory Learning* (ICLR 2026, arXiv:2509.26030).

A small GPT memorises 6 facts about each of 4,096 synthetic people. A few people appear
thousands of times in the training data, most appear once per epoch. The claim to check:
**Muon learns the rare people's facts much faster than Adam**, and the advantage comes from
the VO and FFN weights, not QK.

| paper (160M model, 2^15 people, 10k steps) | rarest group, first-token accuracy |
| --- | ---: |
| Muon | 0.976 ± 0.006 |
| Adam | 0.264 ± 0.048 |
| Muon on VO + FFN only | 0.954 ± 0.021 |
| Muon on QK only | 0.286 ± 0.039 |

## Before Run All

* Right panel → Session options → **Accelerator: GPU T4 x2** (one T4 also works, just slower).
* Internet is not needed.

## What runs, in order

1. Preflight and self-test (checks Muon against an exact SVD, the data construction, and that both optimizers can memorise a batch).
2. **Smoke test**: 300 steps per optimizer at full batch size, to measure speed and peak memory. It prints the time each later phase will take.
3. **Learning-rate sweep**: 3 Adam rates, then 3 Muon rates, starting from the best rate of the first run and going down. The rate with the lowest final answer loss wins (decided before looking at rare-group accuracy).
4. **Main runs**: all-Adam vs all-Muon, 3 seeds, 10,000 steps.
5. **Ablation**: Muon only on VO + FFN, and only on QK, 3 seeds. Runs only if one run takes at most `ABLATION_MAX_MIN` minutes.
6. **Long runs**: all-Adam vs all-Muon, 3 seeds, 30,000 steps (`RUN_LONG`).
7. Results tables and figures, then the **collect cell** with two download links: results, and checkpoints (for the spectral analysis).

The whole notebook fits in one **Save Version** (about 2 hours on T4 x2; the smoke test prints the estimate).

Finished runs are skipped if you re-run a cell, so a crash costs only the run in progress.
"""),

code(r"""
# 1. Preflight
import torch, sys, platform
print("python", sys.version.split()[0], "| torch", torch.__version__)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        print(f"cuda:{i} {torch.cuda.get_device_name(i)}  {free/2**30:.1f} of {total/2**30:.1f} GiB free")
else:
    print("NO GPU -> right panel > Session options > Accelerator = GPU T4 x2")
"""),

code("%%writefile muontail.py\n" + SRC),

code(r"""
# 2. Self-test on this machine's GPU
import importlib, muontail
importlib.reload(muontail)
assert muontail.selftest(), "self-test failed: do not trust the runs below"
"""),

code(r"""
# 3. Settings -- edit here, nowhere else
OUT = "/kaggle/working/outputs"
M, SIZE, STEPS, BATCH = 12, "small", 10000, 64
SEEDS = [0, 1, 2]
# First run (2026-11-28) tried Adam 1e-3..1e-2 and Muon 0.005..0.05: the best of each was the
# smallest rate and higher rates were worse, so this grid starts there and goes down.
ADAM_LRS = [1e-3, 5e-4, 2e-4]
MUON_LRS = [0.005, 0.002, 0.001]
RUN_LONG, LONG_STEPS = True, 30000   # longer all-Adam vs all-Muon runs: does Muon saturate the rare group first?
ABLATION_MAX_MIN = 20          # run the ablation only if one run takes <= this many minutes
REPORT_STEPS = [2000, 5000, STEPS]   # the paper's checkpoints (Tables 3-5)
COMMON = dict(m=M, size=SIZE, steps=STEPS, batch=BATCH, eval_every=500,
              ckpt_steps=",".join(map(str, REPORT_STEPS)))
"""),

code(r"""
# Runner: up to one run per GPU at a time, each in its own process.
# Every run's console goes to outputs/results/log_<name>.txt and is echoed here.
import os, json, time, subprocess, torch

N_GPU = max(1, torch.cuda.device_count())
RUNS, LOGS = f"{OUT}/runs", f"{OUT}/results"
os.makedirs(RUNS, exist_ok=True); os.makedirs(LOGS, exist_ok=True)

def run_name(opt, lr_adam, lr_muon, seed, muon_on="qk,vo,ffn", steps=None):
    tag = "adam" if opt == "adam" else ("muon" if muon_on == "qk,vo,ffn" else "muon-" + muon_on.replace(",", "+"))
    lrs = f"a{lr_adam:g}" if opt == "adam" else f"a{lr_adam:g}_m{lr_muon:g}"
    size = "" if SIZE == "small" else f"_{SIZE}"     # keeps runs of different sizes apart when merged
    return f"{tag}{size}_{lrs}_s{seed}" + (f"_{steps}steps" if steps else "")

def job(opt, lr_adam, lr_muon, seed, muon_on="qk,vo,ffn", **over):
    j = dict(COMMON, opt=opt, lr_adam=lr_adam, lr_muon=lr_muon, seed=seed, muon_on=muon_on)
    j.update(over)
    j["name"] = run_name(opt, lr_adam, lr_muon, seed, muon_on, over.get("steps") if "steps" in over else None)
    return j

def summary(name):
    p = f"{RUNS}/{name}/summary.json"
    return json.load(open(p)) if os.path.exists(p) else None

def run_all(jobs):
    todo = [j for j in jobs if summary(j["name"]) is None]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already done, {len(todo)} to run on {N_GPU} GPU(s)")
    running, pos = {}, {}
    while todo or running:
        for gpu in range(N_GPU):
            if gpu not in running and todo:
                j = todo.pop(0)
                args = ["python", "-u", "muontail.py", "train", "--out", RUNS]
                for k, v in j.items():
                    args += [f"--{k.replace('_', '-')}", str(v)]
                log_path = f"{LOGS}/log_{j['name']}.txt"
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONWARNINGS="ignore")
                running[gpu] = (subprocess.Popen(args, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env),
                                j, log_path)
                pos[log_path] = 0
        time.sleep(5)
        for gpu, (p, j, log_path) in list(running.items()):
            with open(log_path) as f:
                f.seek(pos[log_path]); new = f.read(); pos[log_path] = f.tell()
            if new:
                print(new, end="")
            if p.poll() is not None:
                if p.returncode != 0:
                    print(f"!! {j['name']} FAILED (exit {p.returncode}); last lines of {log_path}:")
                    print("".join(open(log_path).readlines()[-15:]))
                del running[gpu]
"""),

code(r"""
# 4. Smoke test: 300 steps per optimizer at the full batch size.
# Every sequence is padded to the same length, so any full batch is the peak-memory shape;
# the evaluation pass (batch 1024) runs too.
SMOKE = 300
smoke = [job("adam", 2e-3, 0.0, 0, steps=SMOKE, eval_every=SMOKE, ckpt_steps=""),
         job("muon", 2e-3, 0.02, 0, steps=SMOKE, eval_every=SMOKE, ckpt_steps="")]
run_all(smoke)

per_run_min = {}
for j in smoke:
    s = summary(j["name"])
    assert s is not None, f"smoke run {j['name']} failed -- see its log above"
    sec_per_step = s["seconds"] / SMOKE
    per_run_min[j["opt"]] = sec_per_step * STEPS / 60 * 1.1     # +10% for the extra evaluations
    print(f"{j['opt']:5s}: {sec_per_step*1000:.0f} ms/step, peak memory {s.get('peak_mem_gib', '?')} GiB, "
          f"-> about {per_run_min[j['opt']]:.1f} min per {STEPS}-step run")

slowest = max(per_run_min.values())
plan = {"sweep": len(ADAM_LRS) + len(MUON_LRS), "main": 2 * len(SEEDS) - 2, "ablation": 2 * len(SEEDS)}
RUN_ABLATION = slowest <= ABLATION_MAX_MIN
print(f"\nPlan on {N_GPU} GPU(s):")
total = 0
for k, n in plan.items():
    if k == "ablation" and not RUN_ABLATION:
        print(f"  {k:9s} SKIPPED: one run takes {slowest:.1f} min > ABLATION_MAX_MIN = {ABLATION_MAX_MIN}")
        continue
    print(f"  {k:9s} {n:2d} runs  ~{n * slowest / N_GPU:.0f} min"); total += n * slowest / N_GPU
if RUN_LONG:
    n, t = 2 * len(SEEDS), slowest * LONG_STEPS / STEPS
    print(f"  {'long':9s} {n:2d} runs  ~{n * t / N_GPU:.0f} min  ({LONG_STEPS} steps each)"); total += n * t / N_GPU
print(f"  total     ~{total / 60:.1f} h")
"""),

code(r"""
# 5a. Learning-rate sweep for Adam (all weights on Adam), seed 0.
run_all([job("adam", lr, 0.0, 0) for lr in ADAM_LRS])
adam_res = {lr: summary(run_name("adam", lr, 0.0, 0))["final"]["loss"] for lr in ADAM_LRS}
BEST_ADAM = min(adam_res, key=adam_res.get)
print("final answer loss:", {f"{k:g}": round(v, 4) for k, v in adam_res.items()}, "-> best Adam lr", BEST_ADAM)
"""),

code(r"""
# 5b. Learning-rate sweep for Muon (hidden matrices on Muon, the rest on Adam at BEST_ADAM), seed 0.
run_all([job("muon", BEST_ADAM, lr, 0) for lr in MUON_LRS])
muon_res = {lr: summary(run_name("muon", BEST_ADAM, lr, 0))["final"]["loss"] for lr in MUON_LRS}
BEST_MUON = min(muon_res, key=muon_res.get)
print("final answer loss:", {f"{k:g}": round(v, 4) for k, v in muon_res.items()}, "-> best Muon lr", BEST_MUON)
if (len(ADAM_LRS) > 1 and BEST_ADAM == min(ADAM_LRS)) or (len(MUON_LRS) > 1 and BEST_MUON == min(MUON_LRS)):
    print("NOTE: a best rate is the smallest one tried; the optimum may be lower still -- extend the grid down.")
json.dump({"adam": {str(k): v for k, v in adam_res.items()}, "muon": {str(k): v for k, v in muon_res.items()},
           "best_adam": BEST_ADAM, "best_muon": BEST_MUON}, open(f"{LOGS}/lr_sweep.json", "w"), indent=1)
"""),

code(r"""
# 6. Main runs: all-Adam vs all-Muon, every seed (seed 0 is reused from the sweep).
MAIN = {"adam": [job("adam", BEST_ADAM, 0.0, s) for s in SEEDS],
        "muon": [job("muon", BEST_ADAM, BEST_MUON, s) for s in SEEDS]}
run_all(MAIN["adam"] + MAIN["muon"])
"""),

code(r"""
# 7. Ablation: Muon on VO + FFN only, and on QK only (Adam elsewhere). Learning rates fixed, as in the paper.
ABL = {"muon-vo+ffn": [job("muon", BEST_ADAM, BEST_MUON, s, muon_on="vo,ffn") for s in SEEDS],
       "muon-qk": [job("muon", BEST_ADAM, BEST_MUON, s, muon_on="qk") for s in SEEDS]}
if RUN_ABLATION:
    run_all(ABL["muon-vo+ffn"] + ABL["muon-qk"])
else:
    print("ablation skipped (see the smoke-test plan); set RUN_ABLATION = True to force it")
"""),

code(r"""
# 7b. Longer runs: all-Adam vs all-Muon for LONG_STEPS steps, same rates and seeds.
# In the 10k-step runs the rare group was still climbing, mostly during the final learning-rate
# decay. These runs show whether Muon saturates it first, as in the paper (0.976 vs 0.264).
LONG = {"adam": [job("adam", BEST_ADAM, 0.0, s, steps=LONG_STEPS, eval_every=1000,
                     ckpt_steps=f"10000,{LONG_STEPS}") for s in SEEDS],
        "muon": [job("muon", BEST_ADAM, BEST_MUON, s, steps=LONG_STEPS, eval_every=1000,
                     ckpt_steps=f"10000,{LONG_STEPS}") for s in SEEDS]}
if RUN_LONG:
    run_all(LONG["adam"] + LONG["muon"])
else:
    print("long runs skipped (RUN_LONG = False)")
"""),

code(r"""
# 8. Results: rarest-group first-token accuracy at the paper's checkpoints, mean ± std over seeds.
import statistics as st
import matplotlib.pyplot as plt

def curve(name):
    return [json.loads(l) for l in open(f"{RUNS}/{name}/log.jsonl")]

configs = dict(MAIN, **(ABL if RUN_ABLATION else {}))
rows, table = [], {}
for cname, jobs in configs.items():
    logs = [curve(j["name"]) for j in jobs if summary(j["name"])]
    if not logs:
        continue
    table[cname] = {}
    for step in REPORT_STEPS:
        vals = [next(r for r in lg if r["step"] == step)["groups"][str(M)]["fta"] for lg in logs]
        table[cname][step] = vals
        rows.append({"config": cname, "step": step, "rarest_fta_mean": st.mean(vals),
                     "rarest_fta_std": st.stdev(vals) if len(vals) > 1 else 0.0, "seeds": len(vals),
                     "values": vals})
with open(f"{LOGS}/rarest_group_fta.json", "w") as f:
    json.dump(rows, f, indent=1)

print(f"Rarest group (group {M}) first-token accuracy, mean ± std over seeds")
print(f"{'config':14s}" + "".join(f"{'step ' + str(s):>18s}" for s in REPORT_STEPS))
for cname, by_step in table.items():
    print(f"{cname:14s}" + "".join(
        f"{st.mean(v):>11.3f} ± {(st.stdev(v) if len(v) > 1 else 0):.3f}" for v in by_step.values()))

# Pre-registered decision rule: a difference counts only if every seed of one config beats
# every seed of the other (exact permutation test, p = 1/20 with 3 seeds each, one-sided).
def beats(a, b):
    return min(a) > max(b)
if "muon" in table and "adam" in table:
    a, b = table["muon"][STEPS], table["adam"][STEPS]
    print(f"\nMuon > Adam on the rarest group at step {STEPS} for every seed pair: {beats(a, b)}")

# Figure 1: first-token accuracy per frequency group at the end of training.
fig, ax = plt.subplots(figsize=(7, 4))
for cname, jobs in configs.items():
    logs = [curve(j["name"]) for j in jobs if summary(j["name"])]
    if not logs:
        continue
    finals = [lg[-1]["groups"] for lg in logs]
    ys = [st.mean(f[str(g)]["fta"] for f in finals) for g in range(M + 1)]
    ax.plot(range(M + 1), ys, marker="o", label=cname)
ax.set_xlabel("frequency group (0 = most frequent, %d = rarest)" % M)
ax.set_ylabel("first-token accuracy")
ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend()
ax.set_title(f"Accuracy by frequency group at step {STEPS}")
fig.tight_layout(); fig.savefig(f"{LOGS}/fta_by_group.png", dpi=150); plt.show()

# Figure 2: rarest-group accuracy during training.
fig, ax = plt.subplots(figsize=(7, 4))
for cname, jobs in configs.items():
    logs = [curve(j["name"]) for j in jobs if summary(j["name"])]
    if not logs:
        continue
    steps = [r["step"] for r in logs[0]]
    ys = [st.mean(lg[i]["groups"][str(M)]["fta"] for lg in logs) for i in range(len(steps))]
    ax.plot(steps, ys, label=cname)
ax.set_xlabel("training step"); ax.set_ylabel(f"first-token accuracy, group {M}")
ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend()
ax.set_title("Rarest group during training")
fig.tight_layout(); fig.savefig(f"{LOGS}/rarest_over_steps.png", dpi=150); plt.show()

# Long runs: the same table, figure and decision rule at LONG_STEPS.
if RUN_LONG:
    LONG_REPORT = sorted({LONG_STEPS // 3, 2 * LONG_STEPS // 3, LONG_STEPS})
    print(f"\nLong runs ({LONG_STEPS} steps): rarest-group first-token accuracy, mean ± std over seeds")
    print(f"{'config':14s}" + "".join(f"{'step ' + str(s):>18s}" for s in LONG_REPORT))
    long_table, long_rows = {}, []
    fig, ax = plt.subplots(figsize=(7, 4))
    for cname, jobs in LONG.items():
        logs = [curve(j["name"]) for j in jobs if summary(j["name"])]
        if not logs:
            continue
        long_table[cname] = {s: [next(r for r in lg if r["step"] >= s)["groups"][str(M)]["fta"] for lg in logs]
                             for s in LONG_REPORT}
        print(f"{cname:14s}" + "".join(
            f"{st.mean(v):>11.3f} ± {(st.stdev(v) if len(v) > 1 else 0):.3f}" for v in long_table[cname].values()))
        finals = [lg[-1]["groups"] for lg in logs]
        print(f"{'':14s}final FTA by group 0..{M}: " +
              " ".join(f"{st.mean(f[str(g)]['fta'] for f in finals):.2f}" for g in range(M + 1)))
        for s, v in long_table[cname].items():
            long_rows.append({"config": cname, "step": s, "rarest_fta_mean": st.mean(v),
                              "rarest_fta_std": st.stdev(v) if len(v) > 1 else 0.0, "values": v})
        steps = [r["step"] for r in logs[0]]
        ax.plot(steps, [st.mean(lg[i]["groups"][str(M)]["fta"] for lg in logs) for i in range(len(steps))], label=cname)
    json.dump(long_rows, open(f"{LOGS}/rarest_group_fta_long.json", "w"), indent=1)
    if "muon" in long_table and "adam" in long_table:
        print(f"Muon > Adam on the rarest group at step {LONG_STEPS} for every seed pair: "
              f"{beats(long_table['muon'][LONG_STEPS], long_table['adam'][LONG_STEPS])}")
    ax.set_xlabel("training step"); ax.set_ylabel(f"first-token accuracy, group {M}")
    ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend()
    ax.set_title(f"Rarest group, {LONG_STEPS}-step runs")
    fig.tight_layout(); fig.savefig(f"{LOGS}/rarest_over_steps_long.png", dpi=150); plt.show()
"""),

code(r"""
# 9. Collect: two zips with download links. Self-contained, so it still works if a cell above failed.
import os, zipfile, datetime
from IPython.display import FileLink, display

OUT = "/kaggle/working/outputs"
stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")

def make_zip(name, want):
    kept, total = 0, 0
    with zipfile.ZipFile(f"/kaggle/working/{name}", "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(OUT):
            for f in sorted(files):
                p = os.path.join(root, f)
                if want(p):
                    z.write(p, os.path.relpath(p, OUT)); kept += 1; total += os.path.getsize(p)
    print(f"{name}: {kept} files, {total/2**20:.1f} MB")
    display(FileLink(name))

is_ckpt = lambda p: p.endswith(".pt")
make_zip(f"bioqa-results-{stamp}.zip", lambda p: not is_ckpt(p))
# Checkpoints of the main and ablation runs only; the sweep's other rates are not needed.
# Falls back to every checkpoint if the cells defining MAIN / ABL did not run.
keep = {j["name"] for d in (globals().get("MAIN", {}), globals().get("ABL", {}), globals().get("LONG", {}))
        for js in d.values() for j in js}
in_keep = lambda p: not keep or os.path.basename(os.path.dirname(p)) in keep
make_zip(f"bioqa-checkpoints-{stamp}.zip", lambda p: is_ckpt(p) and in_keep(p))
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "kaggle" / "bioqa_tail.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
