#!/usr/bin/env python
"""Algorithm 1 has no noise subtraction; stored runs subtracted 2m/(n+1/2). Exploratory: how much does each number of the geometry section change with the plain distance? Stored answers, no new model output.
open   GreyBox with 8 answers: best-fitting layer and mean over six depths, all pairs and one kind, test and fresh inputs, plain against subtracted.
c24    Claude, 24 questions, 400 of the fresh inputs (G73): agreement with each open model and gain over the best of five embeddings, plain against subtracted.
-> results/t1/checks/plain_distance.json"""
import json, sys
from pathlib import Path
P_ = Path(__file__).resolve().parent / "289_geometry_checks_exploratory.py"; sys.argv = ["x", "part=none"]
src = P_.read_text().split('\nif part == "matrix"')[0]; _f = __file__; __file__ = str(P_); exec(compile(src, str(P_), "exec")); __file__ = _f
from multiprocessing import get_context
def plain(P, seed, N=8): return np.sqrt(np.maximum(g.sq_dist(g.theta_sampled(np.random.default_rng(seed).binomial(N, P), N)), 0))
def one(z):
    S, i = z; m = M[i]; P, H, E, kind = load(S); w = [np.ix_(kind == s, kind == s) for s in np.unique(kind)]; r = {}
    for nm, D in (("subtracted", d8(P[m], 11 + i)), ("plain", plain(P[m], 11 + i))):
        a = rk(D); ak = [rk(D[x]) for x in w]; al, ins = [], []
        for j in range(H[m].shape[1]): h = dH(H[m][:, j]); al.append(rho(a, rk(h))); ins.append(np.mean([rho(p, rk(h[x])) for p, x in zip(ak, w)]))
        L = LAY[m]; r[nm] = {"best layer, all pairs": al[L], "best layer, one kind": ins[L], "six depths, all pairs": np.mean(al), "six depths, one kind": np.mean(ins)}
    return S, m, r
if __name__ == "__main__":
    with get_context("fork").Pool(8) as Po: O = Po.map(one, [(S, i) for S in ("test", "fresh") for i in range(n)], chunksize=1)
    out = {"note": __doc__}
    for S in ("test", "fresh"):
        q = [o[2] for o in O if o[0] == S]; out[S] = {k: {nm: round(float(np.mean([x[nm][k] for x in q])), 4) for nm in ("plain", "subtracted")} | {"largest change of a model": round(float(max(abs(x["plain"][k] - x["subtracted"][k]) for x in q)), 4)} for k in q[0]["plain"]}; print(S, json.dumps(out[S], indent=1))
    (OUT / "plain_distance.json").write_text(json.dumps(out, indent=1)); print("DONE")
