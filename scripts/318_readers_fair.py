#!/usr/bin/env python
"""Two gaps of scripts/317, same data and depths. (1) If the replies are added to QueRE's questions, they must be added to GreyBox too. (2) QueRE has exact probabilities so far; a chat API without log-probabilities gives sampled answers.
Here QueRE also gets 8 answers per question, drawn from its stored probability, like GreyBox. Exploratory, stored data, no bar; reported whatever it shows.  -> results/t1/checks/readers_fair.json"""
import importlib.util, json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; s = importlib.util.spec_from_file_location("a", R / "scripts/315_all_readers.py"); a = importlib.util.module_from_spec(s); s.loader.exec_module(a); g, O, V, eu, f4 = a.g, a.O, a.V, a.eu, a.f4; n, TE, SEL, kind = a.n, a.TE, a.SEL, a.kind
Q = ("GreyBox", "QueRE, exact", "QueRE, 8 answers", "replies", "GreyBox + replies", "QueRE, exact + replies", "QueRE, 8 answers + replies"); PAIR = ((0, 1), (0, 2), (0, 3), (0, 5), (4, 5), (4, 6), (4, 0))
def one(m):
    i = list(g.MODELS).index(m); k0, _, _ = g.select_layer(m, SEL); HH = g.hidden(m)[0]; y = np.load(O / f"real8/{m}.npz")["y"]; v, s_ = (y >= 0).sum(-1), (y == 1).sum(-1); G = eu(2 * np.arcsin(np.sqrt((s_ + .375) / (v + .75))))
    z = np.load(O / f"g88/{m}.npz"); p = np.clip((z["p_yes"] + 1e-6) / (z["p_yes"] + z["p_no"] + 2e-6), 0, 1).astype(float); q8 = (np.random.default_rng(3180 + i).binomial(8, p) + .375) / 8.75; dv, tq, t8 = {q: V[q](p[:1000]) for q in V}, {q: V[q](p[1000:]) for q in V}, {q: V[q](q8[1000:]) for q in V}
    rep = {e: g.cos_dist(np.load(O / f"strong_embed/confirm_replies_{m}_{e}.npy").astype(float)) for e in ("mpnet", "qemb06")}; E = np.load(O / f"g5/confirm/{m}/replies_none.minilm.npy").astype(float); rep["minilm"] = g.cos_dist(E.reshape(n, -1, E.shape[-1]).mean(1)); rG = a.rk(G); out, B = [], []
    for k in range(HH.shape[1]):
        hd, ht = g.cos_dist(HH[SEL][:, k]), g.cos_dist(HH[TE][:, k]); form = max(V, key=lambda q: g.rho(dv[q], hd)); be = max(rep, key=lambda q: g.rho(rep[q], ht)); rr = a.rk(rep[be]); D = (G, tq[form], t8[form], rep[be], rG + rr, a.rk(tq[form]) + rr, a.rk(t8[form]) + rr); ins = lambda M_: float(np.mean([g.rho(M_[np.ix_(kind == c, kind == c)], ht[np.ix_(kind == c, kind == c)]) for c in np.unique(kind)]))
        out.append({"all": [f4(g.rho(M_, ht)) for M_ in D], "inside": [f4(ins(M_)) for M_ in D]}); rg = np.random.default_rng(3190 + i); b = []
        for _ in range(200): u = np.unique(rg.integers(0, n, n)); x = np.ix_(u, u); w = [g.rho(M_[x], ht[x]) for M_ in D]; b.append([w[c] - w[d] for c, d in PAIR])
        B.append(b)
    print(m, k0, flush=True); return k0, out, np.array(B)
def main():
    from multiprocessing import get_context
    with get_context("fork").Pool(8) as P: o = P.map(one, list(g.MODELS), chunksize=1)
    A, I, B = (np.array([[l[w] for l in x[1]] for x in o]) for w in ("all", "inside", "all")); B = np.array([x[2] for x in o]); L = A.shape[1]
    def summ(ks): ix = np.arange(8); M_, N, b = A[ix, ks].mean(0), I[ix, ks].mean(0), B[ix, ks].mean(0); return {"all pairs": dict(zip(Q, map(f4, M_))), "inside kinds": dict(zip(Q, map(f4, N))), "differences": {f"{Q[c]} minus {Q[d]}": [f4(M_[c] - M_[d]), *map(f4, np.percentile(b[:, j], [2.5, 97.5])), int((A[ix, ks][:, c] > A[ix, ks][:, d]).sum())] for j, (c, d) in enumerate(PAIR)}}
    av = {"all pairs": dict(zip(Q, map(f4, A.mean((0, 1))))), "inside kinds": dict(zip(Q, map(f4, I.mean((0, 1))))), "differences": {f"{Q[c]} minus {Q[d]}": [f4(A.mean((0, 1))[c] - A.mean((0, 1))[d]), *map(f4, np.percentile(B.mean((0, 1))[:, j], [2.5, 97.5])), int((A.mean(1)[:, c] > A.mean(1)[:, d]).sum())] for j, (c, d) in enumerate(PAIR)}}
    res = {"mean over the six depths": av, "layer that fits GreyBox": summ([x[0] for x in o])} | {f"stored layer {k + 1} of {L}": summ([k] * 8) for k in range(L)} | {"models": {m: x[1] for m, x in zip(g.MODELS, o)}}
    (R / "results/t1/checks/readers_fair.json").write_text(json.dumps(res, indent=1)); [print(k, json.dumps(v)) for k, v in res.items() if k != "models"]; print("READERS FAIR DONE")
if __name__ == "__main__": main()
