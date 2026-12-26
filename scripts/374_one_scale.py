#!/usr/bin/env python
"""Every number of the geometry section on ONE scale: the mean Spearman correlation over the six stored depths, the same for every reader, plain distance of Algorithm 1. Exploratory re-computation of stored answers, states and embeddings after an outside review (2026-12-26); no new model output.
models  each open model, test and fresh inputs, all pairs and one kind: GreyBox (8 answers), the five embeddings (best = best of five at each depth), the kind label, an AUTOMATIC kind label (k-means, six clusters, of each input embedding; mean of 5 seeds; no person, no kind names)
share   a model's own answers | another model's answers | hidden states of one other model at the same depth index | mean ranked states of the seven others
banks   questions chosen on the seven other models (stored choice), random (stored rule, 40 sets), all 88; fresh and test inputs, all pairs and one kind
claude  200 fresh inputs, 88 questions, 4 answers: agreement with each open model, gain over the best of five embeddings at each depth, bootstrap over inputs; all inputs / six kinds / new kinds; eight questions; and, for comparison, the answers of the OTHER open models (8 answers) on the same inputs
c24     Claude with 24 questions on 400 fresh inputs (G73), plain distance
-> results/t1/checks/one_scale.json"""
import json, sys
from pathlib import Path
_f, _DOC = __file__, __doc__; sys.argv = ["x", "part=none"]
_p = Path(_f).resolve().parent / "355_question_banks.py"; exec(compile(_p.read_text().split("\nif __name__")[0], str(_p), "exec"))
from multiprocessing import get_context
from scipy.stats import rankdata
R_ = Path(_f).resolve().parents[1]; BANK = json.loads((R_ / "results/t1/checks/question_banks_choose.json").read_text()); name = {str(q): i for i, q in enumerate(items)}; n = len(M)
def plainT(P, seed, N=8): return g.theta_sampled(np.random.default_rng(seed).binomial(N, P), N)
r = lambda a, b: float(np.nan_to_num(rho(a, b))); zs = lambda v: (v - v.mean()) / v.std(); D2 = lambda T: g.sq_dist(T)
def kmeans_label(E, seed, k=6):
    from sklearn.cluster import KMeans
    X = E / np.linalg.norm(E, axis=1, keepdims=True); l = KMeans(k, n_init=4, random_state=seed).fit_predict(X); return (l[:, None] != l[None]).astype(float)
def job(z):
    S, i = z; m = M[i]; P, H, E, kind = load(S); ks = [np.ix_(kind == s, kind == s) for s in np.unique(kind)]; J = range(H[m].shape[1]); hs = [dH(H[m][:, j]) for j in J]; hr = [rk(h) for h in hs]; hk = [[rk(h[x]) for x in ks] for h in hs]
    def sc(D, both=True): a = rk(D); al = [r(a, h) for h in hr]; return al, ([float(np.mean([r(rk(D[x]), y) for x, y in zip(ks, q)])) for q in hk] if both else None)
    o = {"GreyBox": sc(D2(plainT(P[m], 11 + i)))}; o |= {k: sc(dH(v[m])) for k, v in E.items()}; o["label"] = sc((kind[:, None] != kind[None]).astype(float), False)
    for e in ("mpnet", "qemb06"): q = [sc(kmeans_label(E[e][m], s)) for s in range(5)]; o["auto label " + e] = [np.mean([x[0] for x in q], 0).tolist(), np.mean([x[1] for x in q], 0).tolist()]
    o["other answers"] = [np.mean([sc(D2(plainT(P[b], 11 + M.index(b))))[0] for b in M if b != m], 0).tolist(), None]
    oh, sv = [], []
    for j in J: q = [rk(dH(H[b][:, min(j, H[b].shape[1] - 1)])) for b in M if b != m]; oh.append(float(np.mean([r(x, hr[j]) for x in q]))); sv.append(r(zs(rankdata(np.mean(q, 0))), hr[j]))
    o["other states"], o["seven states"] = [oh, None], [sv, None]
    T = plainT(P[m], 11 + i); ids = [name[q] for q in BANK[m]["questions chosen by others"]]; rng = np.random.default_rng(374 + i)
    for k in (8, 16, 32):
        if k <= len(ids): o[f"chosen {k}"] = sc(D2(T[:, ids[:k]]))
        q = [sc(D2(T[:, rng.choice(88, k, replace=False)])) for _ in range(40 if k == 8 else 20)]; o[f"random {k}"] = [np.mean([x[0] for x in q], 0).tolist(), np.mean([x[1] for x in q], 0).tolist()]
    return S, m, o
def cl(_):
    O = Path("/data/models/graybox_ws/outputs/g78"); RR = sorted((json.loads(x) for x in open(O / "claude.jsonl")), key=lambda q: q["i"]); ix = np.array([q["i"] for q in RR]); c = np.array([[[a[0], a[0] + a[1]] for a in q["counts"]] for q in RR], float); TH = 2 * np.arcsin(np.sqrt((c[..., 0] + 3 / 8) / (np.maximum(c[..., 1], 1) + 3 / 4)))
    P, H, E, kind = load("fresh"); k2 = kind[ix]; new = np.array([any(w in str(s).lower() for w in ("news", "code", "jail", "inject", "mbpp")) for s in k2]); hid = {m: [dH(H[m][:, j][ix]) for j in range(H[m].shape[1])] for m in M}; A = D2(TH)
    base = {k: {m: dH(v[m][ix]) for m in M} for k, v in E.items() if not k.startswith("r_")}
    for e in ("qemb06", "mpnet"): V = np.load(O / f"claude_replies_{e}.npy").astype(float); base["claude replies " + e] = {m: dH(V) for m in M}
    sm = lambda D, m, x: [r(rk(D[x]), rk(h[x])) for h in hid[m]]
    def gain(sel, B=200):
        x = np.ix_(sel, sel); a = {m: sm(A, m, x) for m in M}; t = {m: {k: sm(base[k][m], m, x) for k in base} for m in M}; bw = {m: [max(base, key=lambda k: t[m][k][j]) for j in range(len(a[m]))] for m in M}; per = {m: float(np.mean([a[m][j] - t[m][bw[m][j]][j] for j in range(len(a[m]))])) for m in M}; rng = np.random.default_rng(7801); bs = []
        for _ in range(B):
            s = np.unique(rng.choice(sel, len(sel))); y = np.ix_(s, s); v = []
            for m in M: aa = sm(A, m, y); need = {k: sm(base[k][m], m, y) for k in set(bw[m])}; v.append(np.mean([aa[j] - need[bw[m][j]][j] for j in range(len(aa))]))
            bs.append(np.mean(v))
        return {"inputs": len(sel), "agreement": {m: float(np.mean(a[m])) for m in M}, "mean": float(np.mean([np.mean(a[m]) for m in M])), "embeddings": {m: {k: float(np.mean(t[m][k])) for k in base} for m in M}, "best of five at each depth": {m: float(np.mean([t[m][bw[m][j]][j] for j in range(len(a[m]))])) for m in M}, "gain by model": per, "above zero": int(sum(v > 0 for v in per.values())), "mean gain": [float(np.mean(list(per.values()))), *map(float, np.percentile(bs, [2.5, 97.5]))]}
    al = np.arange(len(ix)); x = np.ix_(al, al); o = {k: gain(np.flatnonzero(q)) for k, q in (("all", new | True), ("six kinds", ~new), ("new kinds", new))}
    rng = np.random.default_rng(372); rnd = [rng.choice(88, 8, replace=False) for _ in range(40)]; o["eight chosen"] = float(np.mean([np.mean(sm(D2(TH[:, [name[q] for q in BANK[m]["questions chosen by others"][:8]]]), m, x)) for m in M])); o["eight random"] = float(np.mean([[np.mean(sm(D2(TH[:, q]), m, x)) for q in rnd] for m in M]))
    OA = {b: D2(plainT(P[b][ix], 11 + j)) for j, b in enumerate(M)}; o["answers of another open model, same inputs"] = float(np.mean([np.mean(sm(OA[b], m, x)) for m in M for b in M if b != m])); o["states of another open model, same inputs"] = float(np.mean([np.mean([r(rk(hid[b][j]), rk(hid[m][j])) for j in range(len(hid[m]))]) for m in M for b in M if b != m]))
    return "claude", None, o
def run(z): return cl(z) if z == "claude" else job(z)
if __name__ == "__main__":
    out = {"note": _DOC}
    with get_context("fork").Pool(9) as Po:
        for S, m, o in Po.imap_unordered(run, ["claude"] + [(S, i) for S in ("test", "fresh") for i in range(n)], chunksize=1):
            if S == "claude": out["claude"] = o; print("claude", {k: (v["mean"], v["above zero"], v["mean gain"]) if isinstance(v, dict) else v for k, v in o.items()}, flush=True)
            else: out.setdefault(S, {})[m] = o; print(S, m, {k: round(float(np.mean(v[0])), 3) for k, v in o.items()}, flush=True)
    for S in ("test", "fresh"):
        keys = list(out[S][M[0]]); T5 = [k for k in keys if k in ("minilm", "mpnet", "qemb06", "r_mpnet", "r_qemb06")]; mm = {}
        for k in keys: mm[k] = {"all pairs": float(np.mean([np.mean(out[S][m][k][0]) for m in M])), "one kind": None if out[S][M[0]][k][1] is None else float(np.mean([np.mean(out[S][m][k][1]) for m in M]))}
        mm["best of five at each depth"] = {t: float(np.mean([np.mean(np.max([out[S][m][k][q] for k in T5], 0)) for m in M])) for q, t in ((0, "all pairs"), (1, "one kind"))}
        def diff(x, q): v = np.array([np.mean(np.array(out[S][m]["GreyBox"][q]) - (np.max([out[S][m][k][q] for k in T5], 0) if x is None else np.array(out[S][m][x][q]))) for m in M]); b = v[np.random.default_rng(0).integers(0, n, (10000, n))].mean(1); return {"mean, interval over models": [float(v.mean()), *map(float, np.percentile(b, [2.5, 97.5]))], "above zero": int((v > 0).sum())}
        mm["GreyBox minus"] = {f"{l}, {t}": diff(x, q) for l, x in (("best text", None), ("automatic label (mpnet)", "auto label mpnet")) for q, t in ((0, "all pairs"), (1, "one kind"))}
        mm["GreyBox above the label"] = int(sum(np.mean(out[S][m]["GreyBox"][0]) > np.mean(out[S][m]["label"][0]) for m in M)); out[S + " mean"] = mm; print(S, json.dumps(mm, indent=0), flush=True)
    (R_ / "results/t1/checks/one_scale.json").write_text(json.dumps(out, indent=1)); print("DONE")
