import numpy as np
from sim import R, embeddings, ns

def polar(G):
    U, s, Vt = np.linalg.svd(G)
    r = (s > 1e-10 * s[0]).sum()
    return U[:, :r] @ Vt[:r]

def setup(K, alpha, beta, coupled, perm):
    L = int(round(beta * K))
    pi = np.r_[np.full(L, alpha / L), np.full(K - L, (1 - alpha) / (K - L))]
    if perm: pi = np.random.default_rng(0).permutation(pi)
    E, Et = embeddings(K, coupled)
    return pi, E, Et

def probs(W, E, Et):
    Z = Et.T @ W @ E; Z = Z - Z.max(0, keepdims=True)
    S = np.exp(Z); S /= S.sum(0, keepdims=True)
    return S

def one_step_rho(K=60, alpha=0.8, beta=0.2, coupled=False, perm=False, opt="gd", eps=0.05):
    pi, E, Et = setup(K, alpha, beta, coupled, perm)
    W0 = np.zeros((K, K))
    S = probs(W0, E, Et)
    G = Et @ ((S - np.eye(K)) * pi) @ E.T
    D = {"gd": G, "sign": np.sign(G), "muon": polar(G), "muon_ns5": ns(G, 5)}[opt]
    lo, hi = 0.0, 1.0
    while np.diag(probs(-hi * D, E, Et)).max() < 1 - eps: hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.diag(probs(-mid * D, E, Et)).max() >= 1 - eps: hi = mid
        else: lo = mid
    return np.diag(probs(-hi * D, E, Et)).min()

for perm in (False, True):
    for coupled in (False, True):
        row = [f"{o}={one_step_rho(coupled=coupled, perm=perm, opt=o):.3f}" for o in ("gd", "sign", "muon", "muon_ns5")]
        print(f"perm={perm!s:5} coupled={coupled!s:5} one-step min correct prob (max=0.95):", " ".join(row))
