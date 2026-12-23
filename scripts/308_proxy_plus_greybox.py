#!/usr/bin/env python
"""Check asked for by an outside reader (exploratory: stored data, test inputs already used). A user can map a closed model with the hidden states of open models. Does GreyBox improve that map?
proxy = mean of the ranked hidden distances of the other seven models (each at its layer of the paper); one = one other model (mean over seven choices).
sum = z(proxy) + z(GreyBox ranks, 8 answers), equal weights, nothing fitted. Agreement (Spearman) with the target's hidden distances: over all pairs, and after the mean of every pair of kinds is removed (Pearson of ranks).
Bootstrap over inputs, 300 draws.  -> results/t1/checks/proxy_plus.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.argv = ["x", "part=none"]; sp = importlib.util.spec_from_file_location("gc", R / "scripts/289_geometry_checks_exploratory.py"); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
g, M, rk, f = K.g, K.M, K.rk, K.f; P, H, E, kind = K.load("test"); n = len(kind); i0, j0 = K.iu(n); ks = np.unique(kind); c = np.searchsorted(ks, kind); _, G = np.unique(np.minimum(c[i0], c[j0]) * len(ks) + np.maximum(c[i0], c[j0]), return_inverse=True); NG = G.max() + 1
z = lambda v: (v - v.mean()) / v.std()
S = np.stack([z(rk(K.dH(H[m][:, K.LAY[m]]))) for m in M]).astype(np.float32); A = np.stack([z(rk(K.d8(P[m], 11 + i))) for i, m in enumerate(M)]).astype(np.float32); T = np.stack([z(rk(K.dH(E["mpnet"][m]))) for m in M]).astype(np.float32); N = len(M)
X = [S, A, T[:1]]; V = np.concatenate(X); nS, nA = N, N      # every reading is a sum of these rows, so all results follow from their cross products
def cross(w, kinds):
    v = w[i0] * w[j0]; k = v > 0; vk = v[k].astype(np.float32); Y = V[:, k]
    if kinds: gg = G[k]; tot = np.bincount(gg, vk, NG); mu = np.stack([np.bincount(gg, vk * y, NG) for y in Y]) / np.maximum(tot, 1e-9); Y = Y - mu[:, gg]
    else: Y = Y - (Y @ vk / vk.sum())[:, None]
    Y = Y * np.sqrt(vk); return (Y @ Y.T).astype(np.float64)
def read(Cm):
    co = lambda a, b: float(a @ Cm @ b / np.sqrt((a @ Cm @ a) * (b @ Cm @ b))); e = np.eye(len(V)); sd = lambda a: np.sqrt(a @ Cm @ a); r = {}
    for i, m in enumerate(M):
        o = [j for j in range(N) if j != i]; px = e[o].mean(0); gb = e[N + i]; pa = e[[N + j for j in o]].mean(0); s = lambda a, b: a / sd(a) + b / sd(b)
        r[m] = {"greybox": co(gb, e[i]), "one open model": np.mean([co(e[j], e[i]) for j in o]), "one open model + greybox": np.mean([co(s(e[j], gb), e[i]) for j in o]), "proxy": co(px, e[i]), "proxy + greybox": co(s(px, gb), e[i]), "proxy + answers of the others (control)": co(s(px, pa), e[i]), "text": co(e[-1], e[i]), "one open model + text": np.mean([co(s(e[j], e[-1]), e[i]) for j in o])}
    r["mean"] = {k: np.mean([r[m][k] for m in M]) for k in r[M[0]]}; return r
rg = np.random.default_rng(308); B = 300; out = {}; W = [np.ones(n)] + [rg.multinomial(n, np.ones(n) / n).astype(float) for _ in range(B)]
for name, kn in (("all pairs", False), ("kinds removed", True)):
    Q = [read(cross(w, kn)) for w in W]; ci = lambda h: [f(h(Q[0])), *[f(x) for x in np.quantile([h(q) for q in Q[1:]], [.025, .975])]]
    out[name] = {m: {**{k: ci(lambda q: q[m][k]) for k in Q[0][m]}, "gain: one + greybox": ci(lambda q: q[m]["one open model + greybox"] - q[m]["one open model"]), "gain: one + text": ci(lambda q: q[m]["one open model + text"] - q[m]["one open model"]), "gain: proxy + greybox": ci(lambda q: q[m]["proxy + greybox"] - q[m]["proxy"]), "gain: proxy + greybox, over the control": ci(lambda q: q[m]["proxy + greybox"] - q[m]["proxy + answers of the others (control)"])} for m in [*M, "mean"]}
    print(name); [print("  ", m, json.dumps(out[name][m])) for m in out[name]]
(R / "results/t1/checks/proxy_plus.json").write_text(json.dumps({"note": __doc__, **out}, indent=1)); print("PROXY PLUS DONE")
