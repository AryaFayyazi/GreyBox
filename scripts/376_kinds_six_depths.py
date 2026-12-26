#!/usr/bin/env python
"""Is the lead inside one kind of input robust? Six fixed depths, plain distance, 8 answers, stored data only (exploratory; asked for by a reader, 2026-12-26). For each open model and each kind of input alone: GreyBox; each of five embeddings; best of the five per model and depth (Table 1 rule: chosen on the mean over kinds) and per model, depth AND kind (harsher); the mean of the ranked distances of the five embeddings (a combined text reader); GreyBox and that combined text reader together (equal weights). The same combinations over all pairs. Leads with intervals over kinds, over models and over both. -> results/t1/checks/kinds_six_depths.json"""
import json, sys
from pathlib import Path
_f, _DOC = __file__, __doc__
_p = Path(_f).resolve().parent / "374_one_scale.py"; __file__ = str(_p); exec(compile(_p.read_text().split("\nif __name__")[0], str(_p), "exec"))
T5 = ("minilm", "mpnet", "qemb06", "r_mpnet", "r_qemb06")
def one(z):
    S, i = z; m = M[i]; P, H, E, kind = load(S); K = [str(s) for s in np.unique(kind)]; J = range(H[m].shape[1]); G = D2(plainT(P[m], 11 + i)); Et = {k: dH(E[k][m]) for k in T5}; o = {}
    for s in np.unique(kind):
        x = np.ix_(kind == s, kind == s); hr = [rk(dH(H[m][:, j])[x]) for j in J]; a = rk(G[x]); t = {k: rk(Et[k][x]) for k in T5}; zz = lambda v: zs(rankdata(v)); c = zz(np.mean([zz(v) for v in t.values()], 0)); b = zz(zz(a) + c)
        o[str(s)] = {"GreyBox": [r(a, h) for h in hr], **{k: [r(v, h) for h in hr] for k, v in t.items()}, "five embeddings combined": [r(c, h) for h in hr], "GreyBox and text combined": [r(b, h) for h in hr]}
    hr = [rk(dH(H[m][:, j])) for j in J]; zz = lambda v: zs(rankdata(v)); a = rk(G); c = zz(np.mean([zz(rk(v)) for v in Et.values()], 0)); b = zz(zz(a) + c); o["ALL PAIRS"] = {"GreyBox": [r(a, h) for h in hr], "five embeddings combined": [r(c, h) for h in hr], "GreyBox and text combined": [r(b, h) for h in hr]}
    return S, m, o
if __name__ == "__main__":
    out = {"note": _DOC}; raw = {}
    with get_context("fork").Pool(8) as Po:
        for S, m, o in Po.imap_unordered(one, [(S, i) for S in ("test", "fresh") for i in range(n)], chunksize=1): raw.setdefault(S, {})[m] = o
    for S in ("test", "fresh"):
        K = [s for s in raw[S][M[0]] if s != "ALL PAIRS"]; A = lambda k: np.array([[raw[S][m][s][k] for s in K] for m in M]); g_, e5 = A("GreyBox"), np.array([A(k) for k in T5]); bw = e5.mean(2).argmax(0)   # model x depth
        tab1 = np.array([[[e5[bw[i, d], i, s, d] for d in range(g_.shape[2])] for s in range(len(K))] for i in range(n)]); rd = {"GreyBox": g_, "best text, Table 1 rule": tab1, "best text for each kind": e5.max(0), "five embeddings combined": A("five embeddings combined"), "GreyBox and text combined": A("GreyBox and text combined"), **{k: e5[q] for q, k in enumerate(T5)}}
        res = {"kinds": K, "mean by kind": {k: dict(zip(K, v.mean((0, 2)).round(3).tolist())) for k, v in rd.items()}, "mean": {k: float(v.mean()) for k, v in rd.items()}}
        def lead(x, y):
            d = (x - y).mean(2); rng = np.random.default_rng(376); B = 10000; ci = lambda b: np.percentile(b, [2.5, 97.5]).round(4).tolist(); mi, ki = rng.integers(0, n, (B, n)), rng.integers(0, len(K), (B, len(K)))
            return {"mean": float(d.mean()), "over models": ci(d.mean(1)[mi].mean(1)), "over kinds": ci(d.mean(0)[ki].mean(1)), "over both": ci(np.array([d[np.ix_(a, b)].mean() for a, b in zip(mi, ki)])), "models above zero": int((d.mean(1) > 0).sum()), "kinds above zero": int((d.mean(0) > 0).sum()), "cells above zero": [int((d > 0).sum()), d.size], "leave one kind out": [float(np.delete(d, q, 1).mean().round(4)) for q in range(len(K))]}
        res["GreyBox minus"] = {k: lead(g_, rd[k]) for k in rd if k not in ("GreyBox", "GreyBox and text combined")}; res["both combined minus text combined"] = lead(rd["GreyBox and text combined"], rd["five embeddings combined"]); al = {k: np.array([np.mean(raw[S][m]["ALL PAIRS"][k]) for m in M]) for k in raw[S][M[0]]["ALL PAIRS"]}; v = al["GreyBox and text combined"] - al["five embeddings combined"]; res["all pairs"] = {k: float(q.mean()) for k, q in al.items()} | {"GreyBox adds": [float(v.mean()), *np.percentile(v[np.random.default_rng(0).integers(0, n, (10000, n))].mean(1), [2.5, 97.5]).tolist(), int((v > 0).sum())]}; out[S] = res; print(S, json.dumps(res, indent=0), flush=True)
    out["raw"] = raw; (Path(_f).resolve().parents[1] / "results/t1/checks/kinds_six_depths.json").write_text(json.dumps(out, indent=1)); print("DONE")
