#!/usr/bin/env python
"""Hard checks of the eight questions chosen on the seven other models (scripts/355, part=choose). Exploratory; stored data.
For every model: all 88 questions, the chosen 8, 50 random sets of 8, the best input embedding. 8 answers per question; also 88 questions with one answer (88 answers against 64).
Agreement at the layer of the main text, mean over the six stored depths, inside each kind alone (macro mean), and over all pairs with the mean of every pair of kinds removed. Bootstrap over inputs (300 draws, 700 inputs each)
-> results/t1/checks/chosen_bank.json"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

_f, _DOC = __file__, __doc__.split("\n")[0]
sys.argv = ["x", "part=none"]
_p = Path(_f).resolve().parent / "355_question_banks.py"
exec(compile(_p.read_text().split("\nif __name__")[0], str(_p), "exec"))
BANK = json.loads((R / "results/t1/checks/question_banks_choose.json").read_text())
name = {str(q): i for i, q in enumerate(items)}


def arms(m, P, E, seed):
    A8, A1 = sampled(P[m], seed), g.theta_sampled(np.random.default_rng(seed + 1).binomial(1, P[m]), 1)
    b = [name[q] for q in BANK[m]["questions chosen by others"][:8]]
    rng = np.random.default_rng(3560)
    D = {"all 88": g.sq_dist(A8), "chosen 8": g.sq_dist(A8[:, b]), "all 88, one answer": g.sq_dist(A1)}
    for k in range(20):
        D[f"random {k}"] = g.sq_dist(A8[:, rng.choice(88, 8, replace=False)])
    for e in ("minilm", "mpnet", "qemb06"):
        D[f"text {e}"] = dH(E[e][m])
    return D


def one(job):
    t, i = job
    m = M[i]
    P, H, E, kind = load(t)
    D, W, N = arms(m, P, E, 600 + i), [np.flatnonzero(kind == k) for k in np.unique(kind)], len(kind)
    dk = dk_(kind)
    fold = lambda r: {**{k: r[k] for k in ("all 88", "chosen 8", "all 88, one answer")}, "random 8": float(np.mean([v for k, v in r.items() if k.startswith("random")])), "best text": max(v for k, v in r.items() if k.startswith("text"))}  # noqa: E731
    out = {}
    h = dH(H[m][:, LAY[m]])
    y = rk(h)
    out["main layer"] = fold({k: rho(rk(d), y) for k, d in D.items()})
    out["six depths"] = fold({k: np.mean([rho(rk(d), rk(dH(H[m][:, j]))) for j in range(H[m].shape[1])]) for k, d in D.items() if not k.startswith("random") or k in ("random 0", "random 1", "random 2", "random 3", "random 4")})
    ins = lambda d: float(np.mean([rho(rk(d[np.ix_(w, w)]), rk(h[np.ix_(w, w)])) for w in W if len(w) > 20 and np.ptp(d[np.ix_(w, w)][np.triu_indices(len(w), 1)]) > 0]))  # noqa: E731
    out["inside a kind"] = fold({k: ins(d) for k, d in D.items()})
    yk = dk(y)
    out["kinds removed"] = fold({k: float((v := dk(rk(d))) @ yk / np.sqrt((v @ v) * (yk @ yk))) for k, d in D.items()})
    rng, B = np.random.default_rng(3561), []
    for _ in range(200):
        s = rng.choice(N, 500, replace=False)
        x = np.ix_(s, s)
        yy = rk(h[x])
        B.append([rho(rk(D[k][x]), yy) for k in ("all 88", "chosen 8")] + [np.mean([rho(rk(D[f"random {k}"][x]), yy) for k in range(5)]), max(rho(rk(D[k][x]), yy) for k in D if k.startswith("text"))])
    return t, m, out, np.array(B)


if __name__ == "__main__":
    with get_context("fork").Pool(16) as p:
        O_ = p.map(one, [(t, i) for t in ("test", "fresh") for i in range(n)], chunksize=1)
    res = {"note": _DOC, "bank": {m: BANK[m]["questions chosen by others"][:8] for m in M}}
    for t in ("test", "fresh"):
        X = [o for o in O_ if o[0] == t]
        N = {"test": 1440, "fresh": 1000}[t]
        b = np.mean([o[3] for o in X], 0)
        half = np.sqrt(500 / N * 1 / (1 - 500 / N))      # half-sample style scaling: subsample spread to the spread of a full sample
        ci = lambda v: [f4(v.mean()), f4(v.mean() - 1.96 * v.std() * half), f4(v.mean() + 1.96 * v.std() * half)]  # noqa: E731
        res[t] = {"mean": {w: {k: f4(np.mean([o[2][w][k] for o in X])) for k in X[0][2][w]} for w in X[0][2]}, "models": {o[1]: {w: {k: f4(v) for k, v in o[2][w].items()} for w in o[2]} for o in X},
                  "chosen minus all 88": ci(b[:, 1] - b[:, 0]), "chosen minus random": ci(b[:, 1] - b[:, 2]), "chosen minus best text": ci(b[:, 1] - b[:, 3])}
    (R / "results/t1/checks/chosen_bank.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({t: {k: v for k, v in res[t].items() if k != "models"} for t in ("test", "fresh")}, indent=1))
