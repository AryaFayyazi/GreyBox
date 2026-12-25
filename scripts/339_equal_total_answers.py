#!/usr/bin/env python
"""QueRE asks fewer questions than GreyBox, so with 8 answers each it uses fewer answers in all. Here GreyBox keeps only as many of its 88 questions as QueRE has, drawn at random (40 draws, fixed seed), also 8 answers each: equal total.
Same data, depths and layer rule as scripts/318. Exploratory, stored data, no bar; reported whatever it shows.  -> results/t1/checks/equal_total_answers.json"""
import importlib.util, json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; s = importlib.util.spec_from_file_location("a", R / "scripts/315_all_readers.py"); a = importlib.util.module_from_spec(s); s.loader.exec_module(a); g, O, V, eu = a.g, a.O, a.V, a.eu; TE, SEL, kind = a.TE, a.SEL, a.kind
def one(m):
    i = list(g.MODELS).index(m); HH = g.hidden(m)[0]; y = np.load(O / f"real8/{m}.npz")["y"]; v, s_ = (y >= 0).sum(-1), (y == 1).sum(-1); T = 2 * np.arcsin(np.sqrt((s_ + .375) / (v + .75))); z = np.load(O / f"g88/{m}.npz"); nq = z["p_yes"].shape[1]; rg = np.random.default_rng(3390 + i)
    D = [eu(T)] + [eu(T[:, np.sort(rg.choice(T.shape[1], nq, replace=False))]) for _ in range(40)]; al, ins = [], []
    for k in range(HH.shape[1]):
        ht = g.cos_dist(HH[TE][:, k]); al.append([g.rho(d, ht) for d in D]); ins.append([np.mean([g.rho(d[np.ix_(kind == c, kind == c)], ht[np.ix_(kind == c, kind == c)]) for c in np.unique(kind)]) for d in D])
    print(m, nq, T.shape, flush=True); return nq, np.array(al), np.array(ins)
def main():
    from multiprocessing import get_context
    with get_context("fork").Pool(8) as P: o = P.map(one, list(g.MODELS), chunksize=1)
    f = lambda v: round(float(v), 4); q = json.loads((R / "results/t1/checks/readers_fair.json").read_text())["mean over the six depths"]; res = {"questions of QueRE": sorted({x[0] for x in o}), "answers per question": 8}
    for w, j, k in (("all pairs", 1, "all pairs"), ("inside kinds", 2, "inside kinds")):
        A = np.array([x[j].mean(0) for x in o]); b = A[:, 1:].mean(0); res[w] = {"GreyBox, 88 questions": f(A[:, 0].mean()), "GreyBox, as many questions as QueRE, mean of 40 draws": f(b.mean()), "5% and 95% of the draws": [f(np.percentile(b, 5)), f(np.percentile(b, 95))], "QueRE, 8 answers": q[k]["QueRE, 8 answers"], "per model": {m: [f(x[0]), f(x[1:].mean())] for m, x in zip(g.MODELS, A)}}
    (R / "results/t1/checks/equal_total_answers.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
if __name__ == "__main__": main()
