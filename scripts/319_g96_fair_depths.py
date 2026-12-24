#!/usr/bin/env python
"""G96, second analysis (docs/note_G96_depths.md): the readers on G6's 1,000 inputs, averaged over the six stored depths, so that no reader chooses the layer. Replies are added to both sides or to neither. QueRE is also scored with 8 drawn answers.
Uses the generations of scripts/316 (unchanged). SMOKE=<dir>: code check with made-up QueRE answers and SHUFFLED hidden states; prints no agreement and writes nothing. A reading that is constant inside a kind has agreement 0 there.   -> results/t1/g96_fair_depths.json"""
import importlib.util, json, os, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
R = Path(__file__).resolve().parents[1]; sys.argv = ["x", "stage=none"]; s = importlib.util.spec_from_file_location("f", R / "scripts/316_g96_readers_fresh.py"); f = importlib.util.module_from_spec(s)
s.loader.exec_module(f); O, OUT, T6, f4, mod = f.O, f.OUT, f.T6, f.f4, f.mod
Q = ("GreyBox", "QueRE, exact", "QueRE, 8 answers", "replies", "GreyBox + replies", "QueRE, exact + replies", "QueRE, 8 answers + replies"); PAIR = {"F1 all pairs: GreyBox minus QueRE, exact": (0, 0, 1), "F2 all pairs: GreyBox minus replies": (0, 0, 3), "F3 inside a kind: GreyBox minus QueRE, exact": (1, 0, 1), "F4 inside a kind: GreyBox + replies minus QueRE, exact + replies": (1, 4, 5), "no bar, all pairs: GreyBox minus QueRE, 8 answers": (0, 0, 2), "no bar, all pairs: GreyBox minus QueRE, exact + replies": (0, 0, 5), "no bar, all pairs: GreyBox + replies minus QueRE, exact + replies": (0, 4, 5), "no bar, inside a kind: GreyBox minus QueRE, exact + replies": (1, 0, 5)}
def one(m):
    g, g4 = mod("g", "129_infogeom.py"), mod("g4", "132_g4_shift.py"); C = g.contexts(); DEV = np.where(C.split.values == "dev")[0]; SEL = np.random.default_rng(0).choice(DEV, 1000, replace=False); i = list(g.MODELS).index(m); eu = lambda X: np.sqrt(np.maximum(g.sq_dist(X), 0))
    V = {"share, Euclidean": eu, "share, cosine": lambda p: g.cos_dist(p + 1e-9), "angle, Euclidean": lambda p: eu(g.theta(p)), "angle, cosine": lambda p: g.cos_dist(g.theta(p) + 1e-9)}; pr = lambda z: np.clip((z["p_yes"] + 1e-6) / (z["p_yes"] + z["p_no"] + 2e-6), 0, 1).astype(float); n = len(T6); iu = np.triu_indices(n, 1)
    def rk(D): M = np.zeros((n, n)); M[iu] = rankdata(D[iu]); return M + M.T
    HD, HT = g.hidden(m)[0][SEL], np.load(O / f"g6/run/{m}/hidden_none.npz")["h"]; assert HD.shape[1] == HT.shape[1]; dv = {q: V[q](pr(np.load(O / f"g88/{m}.npz"))[:1000]) for q in V}; SM = os.environ.get("SMOKE"); HT = HT[np.random.default_rng(1).permutation(n)] if SM else HT; q = pr(np.load((Path(SM) if SM else OUT) / f"{m}.npz")); assert len(q) == n; q8 = (np.random.default_rng(9620 + i).binomial(8, q) + .375) / 8.75
    G = eu(g.theta_sampled(np.random.default_rng(9600 + i).binomial(8, g4.p_of(np.load(O / f"g6/run/{m}/psi_none.npz"))), 8)); tq, t8 = {x: V[x](q) for x in V}, {x: V[x](q8) for x in V}; rep = {e: g.cos_dist(np.load(O / f"strong_embed/fresh_replies_{m}_{e}.npy").astype(float)) for e in ("mpnet", "qemb06")}; rG = rk(G); rp = {e: rk(rep[e]) for e in rep}; rows, B = [], []; kind = T6["kind"].astype(str).values; KS = [c for c in np.unique(kind) if (kind == c).sum() >= 20]; rh = lambda X, Y: float(np.nan_to_num(g.rho(X, Y))); both = lambda D, ht, u: np.array([[rh(M[np.ix_(u, u)], ht[np.ix_(u, u)]) for M in D], np.mean([[rh(M[np.ix_(w, w)], ht[np.ix_(w, w)]) for M in D] for w in (u[kind[u] == c] for c in KS)], 0)])
    for k in range(HT.shape[1]):
        hd, ht = g.cos_dist(HD[:, k]), g.cos_dist(HT[:, k].astype(float)); form = max(V, key=lambda x: g.rho(dv[x], hd)); be = max(rep, key=lambda e: g.rho(rep[e], ht)); D = (G, tq[form], t8[form], rep[be], rG + rp[be], rk(tq[form]) + rp[be], rk(t8[form]) + rp[be]); rows.append(both(D, ht, np.arange(n))); rg = np.random.default_rng(9630 + i); b = []
        for _ in range(200): u = np.unique(rg.integers(0, n, n)); w = both(D, ht, u); b.append([w[t, c] - w[t, d] for t, c, d in PAIR.values()])
        B.append(b)
    print(m, "ok", len(rows), "depths; largest |agreement|", np.abs(rows).max().round(3) if SM else np.mean(rows, 0).round(4).tolist(), flush=True); return np.array(rows), np.array(B)
if __name__ == "__main__":
    from multiprocessing import get_context
    ms = list(mod("g", "129_infogeom.py").MODELS)
    with get_context("fork").Pool(8) as p: o = p.map(one, ms, chunksize=1)
    A, B = np.array([x[0] for x in o]), np.array([x[1] for x in o]); M, b = A.mean((0, 1)), B.mean((0, 1)); pv = {k: (1 + int((b[:, j] <= 0).sum())) / (len(b) + 1) for j, k in enumerate(PAIR) if k[0] == "F"}; run, adj = 0., {}
    for i, k in enumerate(sorted(pv, key=pv.get)): run = max(run, min(1., (4 - i) * pv[k])); adj[k] = run
    W = ("all pairs", "inside a kind"); A_ = A.mean(1); res = {"mean over models and depths": {w: dict(zip(Q, map(f4, M[t]))) for t, w in enumerate(W)}, "by depth": [{w: dict(zip(Q, map(f4, A[:, k, t].mean(0)))) for t, w in enumerate(W)} for k in range(A.shape[1])], "by model": {m: {w: dict(zip(Q, map(f4, A_[i, t]))) for t, w in enumerate(W)} for i, m in enumerate(ms)}, "differences": {k: {"value": [f4(M[t, c] - M[t, d]), *map(f4, np.percentile(b[:, j], [2.5, 97.5]))], "models ahead": int((A_[:, t, c] > A_[:, t, d]).sum())} | ({"one-sided p, Holm": f4(adj[k]), "pass": bool(adj[k] <= .025 and M[t, c] > M[t, d])} if k in adj else {}) for j, (k, (t, c, d)) in enumerate(PAIR.items())}}
    if os.environ.get("SMOKE"): print("SMOKE OK", list(res["differences"])); sys.exit()
    (R / "results/t1/g96_fair_depths.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); print("G96 FAIR DONE")
