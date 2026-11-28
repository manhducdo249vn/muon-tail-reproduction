import numpy as np, sys

def R(a, b, c):
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    return np.array([[ca*cb*cc - sa*sc, -ca*cb*sc - sa*cc, ca*sb],
                     [sa*cb*cc + ca*sc, -sa*cb*sc + ca*cc, sa*sb],
                     [-sb*cc, sb*sc, cb]])

def embeddings(K, coupled):
    if not coupled:
        return np.eye(K), np.eye(K)
    Et = np.kron(np.eye(K // 3), R(3.638, 2.949, 5.218))
    E = np.kron(np.eye(K // 3), R(1.715, 0.876, 3.098))
    return E, Et

def ns(G, steps):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (np.linalg.norm(G) + 1e-12)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X

def run(K=60, alpha=0.8, beta=0.2, coupled=False, opt="gd", lr=0.2, steps=300, ns_steps=5):
    L = int(round(beta * K))
    pi = np.r_[np.full(L, alpha / L), np.full(K - L, (1 - alpha) / (K - L))]
    E, Et = embeddings(K, coupled)
    W = np.zeros((K, K))
    hist = []
    for t in range(steps + 1):
        Z = Et.T @ W @ E                      # column k = logits for input k
        Z = Z - Z.max(0, keepdims=True)
        S = np.exp(Z); S /= S.sum(0, keepdims=True)
        pc = np.diag(S)                       # correct-class probabilities
        loss = -(pi * np.log(pc)).sum()
        hist.append((loss, pc.max() - pc.min(), pc[:L].mean(), pc[L:].mean()))
        G = Et @ ((S - np.eye(K)) * pi) @ E.T
        if opt == "gd":
            D = G
        elif opt == "sign":
            D = np.sign(G)
        else:
            D = ns(G, ns_steps)
        D = D / (np.linalg.norm(D) + 1e-12) * np.sqrt(K)   # same Frobenius norm for all
        W = W - lr * D
    return np.array(hist)

if __name__ == "__main__":
  for coupled in (False, True):
    print("coupled" if coupled else "decoupled")
    for opt in ("gd", "sign", "muon"):
        h = run(coupled=coupled, opt=opt)
        i = np.argmax(h[:, 1])
        print(f"  {opt:5s} final loss {h[-1,0]:.3f}  max gap {h[i,1]:.3f} at loss {h[i,0]:.3f}  "
              f"final head {h[-1,2]:.3f} tail {h[-1,3]:.3f}  | at step 60: head {h[60,2]:.3f} tail {h[60,3]:.3f}")
