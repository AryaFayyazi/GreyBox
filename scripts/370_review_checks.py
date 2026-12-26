#!/usr/bin/env python
"""Checks after an outside review (2026-12-26). Exploratory: stored answers, states and embeddings of the eight open models; test inputs already used. No new model output.
part=text   agreement of the text embeddings on both input sets at the layer of the main text: best input embedding, best of all five (chosen per model after the fact)
part=models GreyBox minus best text embedding (best of five at each depth) at six depths: every model, number of models above zero, interval over models (bootstrap of the eight models)
part=add    A user has the hidden distances of seven OTHER open models. Do the answers of the target improve this map?
            map(w) = z(mean ranked hidden distances of the others) + w * X.  X is one of
              own answers | own answers minus the mean answers of the others ("own part") | the same own part taken from a wrong model (control) | best text embedding input / replies (control)
            w (grid 0 ... 1) is chosen on the development inputs, on the seven other models only (each in turn as the target, the target model is never used), and then applied to the target on the test and on the fresh inputs.
            Agreement: Spearman (ranks) over all pairs, and mean of the kinds for pairs inside one kind. Bootstrap over inputs, 300 draws, for the mean of eight models.
-> results/t1/checks/review_<part>.json"""
import json, sys
from pathlib import Path
P_ = Path(__file__).resolve().parent / "289_geometry_checks_exploratory.py"; PART = dict(a.split("=") for a in sys.argv[1:])["part"]; sys.argv = ["x", "part=none"]
src = P_.read_text().split('\nif part == "matrix"')[0]; _f = __file__; __file__ = str(P_); exec(compile(src, str(P_), "exec")); __file__ = _f
out = {"note": __doc__, "models": M}; TXT = ("minilm", "mpnet", "qemb06"); GRID = [0, .05, .1, .15, .2, .3, .4, .5, .7, 1.0]
def zz(v): return (v - v.mean()) / v.std()
if PART == "text":
    for S in ("test", "fresh"):
        P, H, E, kind = load(S); r = {}
        for i, m in enumerate(M):
            h = rk(dH(H[m][:, LAY[m]])); e = {k: rho(rk(dH(v[m])), h) for k, v in E.items()}; r[m] = {"greybox": f(rho(rk(d8(P[m], 11 + i)), h)), "best input": f(max(e[k] for k in TXT)), "best of five": f(max(e.values())), "which": max(e, key=e.get)}
        out[S] = {"models": r, "mean": {k: f(np.mean([r[m][k] for m in M])) for k in ("greybox", "best input", "best of five")}}; print(S, out[S]["mean"], flush=True)
if PART == "models":
    for S in ("test", "fresh"):
        P, H, E, kind = load(S); d, din = [], []; ks = np.unique(kind)
        for i, m in enumerate(M):
            A = d8(P[m], 11 + i); T = {k: dH(v[m]) for k, v in E.items()}; al, ins = [], []
            for j in range(H[m].shape[1]):
                D = dH(H[m][:, j]); h = rk(D); al.append(rho(rk(A), h) - max(rho(rk(v), h) for v in T.values())); w = [np.ix_(kind == s, kind == s) for s in ks]; hh = [rk(D[x]) for x in w]; q = lambda V: np.mean([rho(rk(V[x]), y) for x, y in zip(w, hh)]); ins.append(q(A) - max(q(v) for v in T.values()))
            d.append(np.mean(al)); din.append(np.mean(ins))
        def ci(v): v = np.array(v); b = v[np.random.default_rng(0).integers(0, n, (10000, n))].mean(1); return [f(v.mean()), *[f(q) for q in np.percentile(b, [2.5, 97.5])]]
        out[S] = {"all pairs": {"by model": dict(zip(M, map(f, d))), "above zero": int((np.array(d) > 0).sum()), "mean, interval over models": ci(d)}, "one kind": {"by model": dict(zip(M, map(f, din))), "above zero": int((np.array(din) > 0).sum()), "mean, interval over models": ci(din)}}; print(S, json.dumps(out[S]), flush=True)
if PART == "add":
    devs = np.random.default_rng(370).choice(dev, 700, replace=False)
    def load_dev():
        P = {m: g.p_yes(m)[0][devs] for m in M}; H = {m: g.hidden(m)[0][devs] for m in M}
        return P, H, None, np.array([str(v) for v in C.source.values[devs]])
    def mats(S):
        P, H, E, kind = load_dev() if S == "dev" else load(S); N = len(kind)

        return {"A": {m: rk(d8(P[m], 11 + i)).astype(np.float32) for i, m in enumerate(M)}, "H": {m: rk(dH(H[m][:, LAY[m]])).astype(np.float32) for m in M}, "E": None if E is None else {k: {m: rk(dH(v[m])).astype(np.float32) for m in M} for k, v in E.items()}, "kind": kind}
    def base(D, a, ex=()): return zz(np.mean([D["H"][b] for b in M if b != a and b not in ex], 0))
    def own(D, a, ans, ex=()): return D["A"][ans] - np.mean([D["A"][b] for b in M if b not in (a, ans) and b not in ex], 0)
    def pear_kind(v, h, idx): return float(np.mean([np.corrcoef(rankdata(v[k]), rankdata(h[k]))[0, 1] for k in idx]))
    def kidx(kind): i, j = iu(len(kind)); return [np.where((kind[i] == s) & (kind[j] == s))[0] for s in np.unique(kind)]
    sp_ = lambda v, h: float(np.corrcoef(rankdata(v), h)[0, 1])
    D = mats("dev"); K = kidx(D["kind"]); W = {}
    for goal in ("all pairs", "one kind"):
        W[goal] = {}
        for X in ("own answers", "own part"):
            tab = np.zeros((n, n, len(GRID)))            # left-out target, training target, w
            for i, m in enumerate(M):
                for j, b in enumerate(M):
                    if i == j: continue
                    B = base(D, b, (m,)); x = D["A"][b] if X == "own answers" else own(D, b, b, (m,)); tab[i, j] = [sp_(B + w * x, D["H"][b]) if goal == "all pairs" else pear_kind(B + w * x, D["H"][b], K) for w in GRID]
            W[goal][X] = {m: GRID[int(tab[i][[j for j in range(n) if j != i]].mean(0).argmax())] for i, m in enumerate(M)}; print(goal, X, W[goal][X], flush=True)
    out["weights"] = W
    for S in ("test", "fresh"):
        D = mats(S); kind = D["kind"]; N = len(kind); res_ = {}
        def score(goal, I=None):
            """mean over models of each map; I = bootstrap sample of inputs (weights of the pairs)"""
            i0, j0 = iu(N)
            if I is None: keep = None; ks = kidx(kind)
            else:
                c = np.bincount(I, minlength=N); keep = np.where((c[i0] > 0) & (c[j0] > 0))[0]; keep = np.repeat(keep, (c[i0] * c[j0])[keep]); keep = np.random.default_rng(1).choice(keep, 150000, replace=False) if len(keep) > 150000 else keep; ks = [np.where((kind[i0[keep]] == s) & (kind[j0[keep]] == s))[0] for s in np.unique(kind)]
            R = {}
            for i, m in enumerate(M):
                t = lambda v: v if keep is None else v[keep]; h = t(D["H"][m]); B = t(base(D, m)); wrong = M[(i + 1) % n]; w1, w2 = W[goal]["own answers"][m], W[goal]["own part"][m]
                V = {"seven open models": B, "GreyBox alone": t(D["A"][m]), "+ own answers": B + w1 * t(D["A"][m]), "+ own part": B + w2 * t(own(D, m, m)), "+ own part of a wrong model": B + w2 * t(own(D, m, wrong)), "+ text (input)": B + w1 * t(D["E"]["mpnet"][m]), "+ text (replies)": B + w1 * t(D["E"]["r_mpnet"][m])}
                for k, v in V.items(): R.setdefault(k, []).append(sp_(v, rankdata(h)) if goal == "all pairs" else pear_kind(v, h, ks))
            return {k: np.array(v) for k, v in R.items()}
        for goal in ("all pairs", "one kind"):
            p = score(goal); rng = np.random.default_rng(3); bt = [score(goal, rng.integers(0, N, N)) for _ in range(100)]
            res_[goal] = {"mean": {k: f(v.mean()) for k, v in p.items()}, "gain over seven open models": {k: [f((v - p["seven open models"]).mean()), *[f(q) for q in np.percentile([(b[k] - b["seven open models"]).mean() for b in bt], [2.5, 97.5])], "models above zero: %d" % ((v - p["seven open models"]) > 0).sum()] for k, v in p.items() if k.startswith("+")}, "by model": {k: dict(zip(M, map(f, v))) for k, v in p.items()}}; print(S, goal, json.dumps(res_[goal]["mean"]), json.dumps(res_[goal]["gain over seven open models"]), flush=True)
        out[S] = res_
(OUT / f"review_{PART}.json").write_text(json.dumps(out, indent=1)); print("REVIEW CHECK DONE", PART)
