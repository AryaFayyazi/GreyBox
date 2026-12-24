#!/usr/bin/env python
"""Is the lead of GreyBox over the other readers of a closed model a product of the layer? scripts/315 uses the layer that fits GreyBox best on development inputs. Here every reader is compared at each of the six stored depths,
and at the layer that fits QUERE best on development inputs. Rivals keep their favourable choices, made again at each depth: QueRE's form on development inputs, the embedder after the fact. Exploratory, stored data, no bar; reported whatever it shows.
-> results/t1/checks/readers_by_depth.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
R = Path(__file__).resolve().parents[1]; s = importlib.util.spec_from_file_location("a", R / "scripts/315_all_readers.py"); a = importlib.util.module_from_spec(s); s.loader.exec_module(a); g, O, V, eu, f4 = a.g, a.O, a.V, a.eu, a.f4; n, TE, SEL, kind = a.n, a.TE, a.SEL, a.kind; Q = ("GreyBox", "QueRE questions", "embedded replies", "QueRE + replies")
def one(m):
    i = list(g.MODELS).index(m); k0, _, _ = g.select_layer(m, SEL); HH = g.hidden(m)[0]; y = np.load(O / f"real8/{m}.npz")["y"]; v, s_ = (y >= 0).sum(-1), (y == 1).sum(-1); G = eu(2 * np.arcsin(np.sqrt((s_ + .375) / (v + .75))))
    z = np.load(O / f"g88/{m}.npz"); p = np.clip((z["p_yes"] + 1e-6) / (z["p_yes"] + z["p_no"] + 2e-6), 0, 1).astype(float); dv, tq = {q: V[q](p[:1000]) for q in V}, {q: V[q](p[1000:]) for q in V}
    rep = {e: g.cos_dist(np.load(O / f"strong_embed/confirm_replies_{m}_{e}.npy").astype(float)) for e in ("mpnet", "qemb06")}; E = np.load(O / f"g5/confirm/{m}/replies_none.minilm.npy").astype(float); rep["minilm"] = g.cos_dist(E.reshape(n, -1, E.shape[-1]).mean(1)); out, B = [], []
    for k in range(HH.shape[1]):
        hd, ht = g.cos_dist(HH[SEL][:, k]), g.cos_dist(HH[TE][:, k]); fit = {q: g.rho(dv[q], hd) for q in V}; form = max(fit, key=fit.get); be = max(rep, key=lambda q: g.rho(rep[q], ht)); D = dict(zip(Q, (G, tq[form], rep[be], a.rk(tq[form]) + a.rk(rep[be])))); ins = lambda M_: float(np.mean([g.rho(M_[np.ix_(kind == c, kind == c)], ht[np.ix_(kind == c, kind == c)]) for c in np.unique(kind)]))
        out.append({"all": [f4(g.rho(D[q], ht)) for q in Q], "inside": [f4(ins(D[q])) for q in Q], "QueRE fit on development": f4(fit[form])}); rg = np.random.default_rng(3170 + i); b = []
        for _ in range(200): u = np.unique(rg.integers(0, n, n)); x = np.ix_(u, u); w = [g.rho(D[q][x], ht[x]) for q in Q]; b.append([w[0] - w[j] for j in (1, 2, 3)])
        B.append(b)
    print(m, k0, json.dumps(out), flush=True); return k0, out, np.array(B)
def main():
    from multiprocessing import get_context
    with get_context("fork").Pool(8) as P: o = P.map(one, list(g.MODELS), chunksize=1)
    A, I, B = np.array([[l["all"] for l in x[1]] for x in o]), np.array([[l["inside"] for l in x[1]] for x in o]), np.array([x[2] for x in o]); L = A.shape[1]; kq = [int(np.argmax([l["QueRE fit on development"] for l in x[1]])) for x in o]; kg = [int(x[0]) for x in o]
    def summ(ks): ix = np.arange(8); M_, N, b = A[ix, ks].mean(0), I[ix, ks].mean(0), B[ix, ks].mean(0); return {"all pairs": dict(zip(Q, map(f4, M_))), "inside kinds": dict(zip(Q, map(f4, N))), "GreyBox minus": {q: [f4(M_[0] - M_[j]), *map(f4, np.percentile(b[:, j - 1], [2.5, 97.5]))] for j, q in enumerate(Q) if j}, "models ahead of all rivals": int((A[ix, ks][:, 0] > A[ix, ks][:, 1:].max(1)).sum())}
    res = {"layer that fits GreyBox": summ(kg), "layer that fits QueRE": summ(kq), "chosen": {m: [a_, b_] for m, a_, b_ in zip(g.MODELS, kg, kq)}} | {f"stored layer {k + 1} of {L}": summ([k] * 8) for k in range(L)} | {"models": {m: x[1] for m, x in zip(g.MODELS, o)}}
    (R / "results/t1/checks/readers_by_depth.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "models"}, indent=1)); print("READERS BY DEPTH DONE")
if __name__ == "__main__": main()
