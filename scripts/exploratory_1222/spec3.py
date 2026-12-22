"""robustness of the pairing test to the layer, and a fit of the scores (log odds) instead of the angles. Exploratory."""
import sys, json, itertools, numpy as np
src = open("/tmp/claude-1006/s/741388786272/scratchpad/rev/x.py").read().split("M=list(g.MODELS)")[0]; exec(src)
M = list(g.MODELS); n = 8; T = {}; HH = {}; KL = {}; PP = {}
for m in M: k, layer, _ = g.select_layer(m, sel); p, items = g.p_yes(m); H, l = g.hidden(m); T[m] = g.theta(p); PP[m] = p; HH[m] = H; KL[m] = k; print(m, layer, l, flush=True)
E = {a: T[a] - np.mean([T[b] for b in M if b != a], 0) for a in M}; nm = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True); perms = list(itertools.permutations(range(n))); out = {}
def ranks(W): s = np.array([W[range(n), p].sum() for p in perms]); return int(1 + (s > np.trace(W) + 1e-12).sum())
L = min(H.shape[1] for H in HH.values()); acc = 0
for j in range(L):
    P = {m: prep(nm(HH[m][:, j])) for m in M}; A = np.zeros((n, n)); W = np.zeros((n, n))
    for i, a in enumerate(M):
        for q, b in enumerate(M): Q = fit(P[b], E[a][dev]); A[i, q] = r2(E[a][te], Q); W[i, q] = r2(E[a][te], Q, kt)
    acc = acc + np.stack([A, W]); out[f"layer {j}"] = dict(all=A.tolist(), within=W.tolist(), rank=[ranks(A), ranks(W)]); print("stored layer", j, "rank all/within", out[f"layer {j}"]["rank"], "own-foreign", (np.trace(W) / n - W[~np.eye(n, dtype=bool)].mean()).round(4), flush=True)
out["mean over layers"] = dict(rank=[ranks(acc[0]), ranks(acc[1])]); print("mean over layers", out["mean over layers"])
lo = {}
for m in M:
    p = np.clip(PP[m].astype(float), 1e-3, 1 - 1e-3); z = np.log(p / (1 - p)); q = fit(prep(nm(HH[m][:, KL[m]])), z[dev]); th = 2 * np.arcsin(np.sqrt(1 / (1 + np.exp(-q)))); lo[m] = [float(r2(z[te], q)), float(r2(z[te], q, kt)), float(r2(T[m][te], th))]; print(m, "scores: R2, R2 within, R2 of the angles after the transform", np.round(lo[m], 3), flush=True)
out["scores"] = lo; json.dump(out, open("/tmp/claude-1006/s/741388786272/scratchpad/t5d/spec3.json", "w"), indent=1); print("DONE3")
