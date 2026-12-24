#!/usr/bin/env python
"""Every reader of a closed model that we have, side by side, on G1's 1,440 held-out inputs and hidden states. A reader sends inputs to THIS model through its API and uses only the text (or yes/no probabilities) that comes back.
No new model output: all sides are stored. Written after the single tests were known (G5, G88, strong embedders), so this is a summary with one common protocol, not a new test. Choices that favour the rivals:
QueRE has exact probabilities and its best of four forms (development inputs); embedded replies have the best of three embedders per model AFTER the fact; the combination of the two is the mean of their ranks.
GreyBox has the 8 answers per question that the models really wrote (scripts/306).   -> results/t1/checks/all_readers.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
R = Path(__file__).resolve().parents[1]; sys.argv = ["x", "stage=none"]
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
g = mod("g", "129_infogeom.py"); C = g.contexts(); TE = np.where(C.split.values == "confirm")[0]; DEV = np.where(C.split.values == "dev")[0]; SEL = np.random.default_rng(0).choice(DEV, 1000, replace=False); O = Path("/data/models/graybox_ws/outputs")
eu = lambda X: np.sqrt(np.maximum(g.sq_dist(X), 0)); V = {"share, Euclidean": eu, "share, cosine": lambda p: g.cos_dist(p + 1e-9), "angle, Euclidean": lambda p: eu(g.theta(p)), "angle, cosine": lambda p: g.cos_dist(g.theta(p) + 1e-9)}; kind = np.array([str(q) for q in C.source.values[TE]]); f4 = lambda x: round(float(x), 4); n = len(TE)
iu = np.triu_indices(n, 1); rk = lambda D: (lambda M, v: (M.__setitem__(iu, v), M + M.T)[1])(np.zeros((n, n)), rankdata(D[iu]));
def one(m):
    if True:
        i = list(g.MODELS).index(m)
        k, _, _ = g.select_layer(m, SEL); H = g.hidden(m)[0][:, k]; hd, ht = g.cos_dist(H[SEL]), g.cos_dist(H[TE]); y = np.load(O / f"real8/{m}.npz")["y"]; v, s = (y >= 0).sum(-1), (y == 1).sum(-1); G = eu(2 * np.arcsin(np.sqrt((s + .375) / (v + .75))))
        z = np.load(O / f"g88/{m}.npz"); p = np.clip((z["p_yes"] + 1e-6) / (z["p_yes"] + z["p_no"] + 2e-6), 0, 1).astype(float); form = max(V, key=lambda q: g.rho(V[q](p[:1000]), hd)); Dq = V[form](p[1000:])
        rep = {e: g.cos_dist(np.load(O / f"strong_embed/confirm_replies_{m}_{e}.npy").astype(float)) for e in ("mpnet", "qemb06")}; E = np.load(O / f"g5/confirm/{m}/replies_none.minilm.npy").astype(float); rep["minilm"] = g.cos_dist(E.reshape(n, -1, E.shape[-1]).mean(1)); be = max(rep, key=lambda q: g.rho(rep[q], ht)); Dr = rep[be]; Dc = rk(Dq) + rk(Dr)
        D = {"GreyBox": G, "QueRE questions": Dq, "embedded replies": Dr, "QueRE + replies": Dc}; ins = lambda M_: np.mean([g.rho(M_[np.ix_(kind == s_, kind == s_)], ht[np.ix_(kind == s_, kind == s_)]) for s_ in np.unique(kind)])
        r = {q: {"all pairs": f4(g.rho(M_, ht)), "inside kinds": f4(ins(M_))} for q, M_ in D.items()}; best = max(list(D)[1:], key=lambda q: r[q]["all pairs"]); rg = np.random.default_rng(3150 + i); B = []
        for _ in range(300): u = np.unique(rg.integers(0, n, n)); x = np.ix_(u, u); w = {q: g.rho(M_[x], ht[x]) for q, M_ in D.items()}; B.append([w["GreyBox"] - w[q] for q in list(D)[1:]] + [w["GreyBox"] - w[best]])
        B = np.array(B); o = r | {"embedder": be, "QueRE form": form, "best rival": best, "GreyBox minus best rival": [f4(r["GreyBox"]["all pairs"] - r[best]["all pairs"]), *[f4(q) for q in np.percentile(B[:, -1], [2.5, 97.5])]]}; print(m, json.dumps(o), flush=True); return o, B
def main():
    from multiprocessing import get_context
    with get_context("fork").Pool(8) as P: out = P.map(one, list(g.MODELS), chunksize=1)
    res = {m: x[0] for m, x in zip(g.MODELS, out)}; boots = [x[1] for x in out]; M_ = np.mean(boots, 0); ms = {q: {w: f4(np.mean([res[m][q][w] for m in g.MODELS])) for w in ("all pairs", "inside kinds")} for q in ("GreyBox", "QueRE questions", "embedded replies", "QueRE + replies")}
    res["mean"] = ms | {"GreyBox minus": {q: [f4(ms["GreyBox"]["all pairs"] - ms[q]["all pairs"]), *[f4(x) for x in np.percentile(M_[:, j], [2.5, 97.5])]] for j, q in enumerate(("QueRE questions", "embedded replies", "QueRE + replies"))}, "models where GreyBox is ahead of the best rival": int(sum(res[m]["GreyBox minus best rival"][0] > 0 for m in g.MODELS)), "with an interval above zero": int(sum(res[m]["GreyBox minus best rival"][1] > 0 for m in g.MODELS))}
    (R / "results/t1/checks/all_readers.json").write_text(json.dumps(res, indent=1)); print("ALL READERS DONE", json.dumps(res["mean"]))
if __name__ == "__main__": main()
