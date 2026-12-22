"""Is there a component of the answers that belongs to THIS model's state? Exploratory, G1 data (4,800 inputs, 88 questions, 8 open models), same ridge / layers / split as slice2.py.
Residual angle of model a: e_a = theta_a - mean of theta over the other seven models. Predict e_a from the own state and from each foreign state."""
import sys, json, numpy as np
src = open("/tmp/claude-1006/s/741388786272/scratchpad/rev/x.py").read().split("M=list(g.MODELS)")[0]; exec(src)
from scipy.stats import spearmanr, rankdata
M = list(g.MODELS); T = {}; PR = {}; DH = {}; te_h = {}
for m in M:
    k, layer, _ = g.select_layer(m, sel); p, items = g.p_yes(m); H, _l = g.hidden(m); T[m] = g.theta(p); X = H[:, k] / np.linalg.norm(H[:, k], axis=1, keepdims=True); PR[m] = prep(X); te_h[m] = X[te].astype(float); print(m, layer, flush=True)
E = {a: T[a] - np.mean([T[b] for b in M if b != a], 0) for a in M}; n = len(M); R = np.zeros((n, n)); Rw = np.zeros((n, n)); PRED = {}
for i, a in enumerate(M):
    for j, b in enumerate(M): Q = fit(PR[b], E[a][dev]); PRED[a, b] = Q; R[i, j] = r2(E[a][te], Q); Rw[i, j] = r2(E[a][te], Q, kt)
    print(a, "own", R[i, i].round(3), Rw[i, i].round(3), "foreign mean", np.delete(R[i], i).mean().round(3), np.delete(Rw[i], i).mean().round(3), "best foreign", np.delete(R[i], i).max().round(3), np.delete(Rw[i], i).max().round(3), "share of var of theta that is residual", ((E[a][te] - E[a][te].mean(0)) ** 2).sum() / ((T[a][te] - T[a][te].mean(0)) ** 2).sum(), flush=True)
# paired bootstrap over test inputs: own minus best foreign (within kind)
rg = np.random.default_rng(5); B = [rg.integers(0, len(te), len(te)) for _ in range(500)]; out = {"models": M, "R2 all": R.tolist(), "R2 within": Rw.tolist(), "boot": {}}
for i, a in enumerate(M):
    f = max((b for b in M if b != a), key=lambda b: Rw[i, M.index(b)]); Y = E[a][te]; d = [r2(Y[s], PRED[a, a][s], kt[s]) - r2(Y[s], PRED[a, f][s], kt[s]) for s in B]; out["boot"][a] = [f, float(Rw[i, i] - Rw[i, M.index(f)]), *map(float, np.percentile(d, [2.5, 97.5]))]; print(a, out["boot"][a], flush=True)
# geometry: residual distances. squared distances of the residual reading against own / foreign states, given the seven-model consensus
iu = np.triu_indices(len(te), 1); s = np.random.default_rng(0).choice(len(iu[0]), 300000, replace=False); I, J = iu[0][s], iu[1][s]
rk = lambda v: (rankdata(v) - rankdata(v).mean()); dist = lambda X: np.linalg.norm(X[I] - X[J], axis=1)
dh = {m: rk(1 - (te_h[m][I] * te_h[m][J]).sum(1)) for m in M}; dt = {m: rk(dist(T[m][te])) for m in M}
def partial(x, y, Z): Z = np.stack(Z, 1); f = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]; a, b = f(x), f(y); return float(a @ b / np.sqrt((a @ a) * (b @ b)))
P = np.zeros((n, n))
for i, a in enumerate(M):
    for j, b in enumerate(M): P[i, j] = partial(dt[a], dh[b], [dt[c] for c in M if c not in (a,)] )
print("partial rho: answers of row model vs state of column model, given the answers of the seven other models\n", P.round(3)); out["partial"] = P.tolist()
# matching: does the own state fit the own residual best (row and column permutation)
import itertools
W = Rw; obs = np.trace(W); perm = [sum(W[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n))]; print("matching: rank of the true pairing", 1 + sum(v > obs + 1e-12 for v in perm), "of", len(perm), "p", np.mean(np.array(perm) >= obs - 1e-12)); out["matching"] = [1 + int(sum(v > obs + 1e-12 for v in perm)), len(perm)]
perm = [sum(P[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n))]; print("matching distances: rank", 1 + sum(v > np.trace(P) + 1e-12 for v in perm)); out["matching_dist"] = [1 + int(sum(v > np.trace(P) + 1e-12 for v in perm)), len(perm)]
json.dump(out, open("/tmp/claude-1006/s/741388786272/scratchpad/t5d/specific.json", "w"), indent=1); print("DONE")
