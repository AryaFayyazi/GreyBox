#!/usr/bin/env python
"""Equal tuning of GreyBox and QueRE (exploratory; both input sets are already used). scripts/318 and 319 let QueRE choose the best of four distance forms per model and depth on development inputs; GreyBox had one fixed form.
Here both choose from the same four forms by the same rule: (own) on development inputs of the model; (others) on development inputs of the other seven models, which needs no hidden state of the model that is read. Both with exact probabilities and with 8 drawn answers.  -> results/t1/checks/equal_forms.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.argv = ["x", "stage=none"]; s = importlib.util.spec_from_file_location("f", R / "scripts/316_g96_readers_fresh.py"); f = importlib.util.module_from_spec(s); s.loader.exec_module(f); O, OUT, T6, mod = f.O, f.OUT, f.T6, f.mod
g, g4 = mod("g", "129_infogeom.py"), mod("g4", "132_g4_shift.py"); eu = lambda X: np.sqrt(np.maximum(g.sq_dist(X), 0)); V = {"share, Euclidean": eu, "share, cosine": lambda p: g.cos_dist(p + 1e-9), "angle, Euclidean": lambda p: eu(g.theta(p)), "angle, cosine": lambda p: g.cos_dist(g.theta(p) + 1e-9)}
pr = lambda z: np.clip((z["p_yes"] + 1e-6) / (z["p_yes"] + z["p_no"] + 2e-6), 0, 1).astype(float); C = g.contexts(); DEV = np.where(C.split.values == "dev")[0]; TE = np.where(C.split.values != "dev")[0]; SEL = np.random.default_rng(0).choice(DEV, 1000, replace=False); MS = list(g.MODELS)
def one(m):
    i = MS.index(m); H = g.hidden(m)[0]; H6 = np.load(O / f"g6/run/{m}/hidden_none.npz")["h"].astype(float); P = np.asarray(g.p_yes(m)[0], float); q = pr(np.load(O / f"g88/{m}.npz")); assert len(P) == len(C) and len(q) == 1000 + len(TE), (P.shape, q.shape)
    sm = lambda p, r: (np.random.default_rng(r + i).binomial(8, p) + .375) / 8.75; dat = {"GreyBox": (P[SEL], P[TE], g4.p_of(np.load(O / f"g6/run/{m}/psi_none.npz")).astype(float)), "QueRE": (q[:1000], q[1000:], pr(np.load(OUT / f"{m}.npz")))}
    kinds = (C.kind.astype(str).values[TE] if "kind" in C else C.source.astype(str).values[TE], T6["kind"].astype(str).values); out = {}
    for a, (d, t, n6) in dat.items():
        for w in ("exact", "8 answers"):
            X = [z if w == "exact" else sm(z, r) for z, r in ((d, 9700), (t, 9710), (n6, 9720))]; r = np.zeros((4, H.shape[1], 5))
            for j, v in enumerate(V.values()):
                DD = [v(x) for x in X]
                for k in range(H.shape[1]):
                    hs = [g.cos_dist(H[SEL][:, k]), g.cos_dist(H[TE][:, k]), g.cos_dist(H6[:, k])]; r[j, k, :3] = [g.rho(A, B) for A, B in zip(DD, hs)]
                    for b in (0, 1): kd = kinds[b]; r[j, k, 3 + b] = np.mean([np.nan_to_num(g.rho(DD[1 + b][np.ix_(kd == c, kd == c)], hs[1 + b][np.ix_(kd == c, kd == c)])) for c in np.unique(kd) if (kd == c).sum() >= 20])
            out[a, w] = r
    print(m, flush=True); return out
if __name__ == "__main__":
    from multiprocessing import get_context
    with get_context("fork").Pool(8) as p: o = p.map(one, MS, chunksize=1)
    res = {}; N = ("all pairs, 1,440 used inputs", "all pairs, 1,000 newer inputs", "inside a kind, 1,440", "inside a kind, 1,000")
    for a in ("GreyBox", "QueRE"):
        for w in ("exact", "8 answers"):
            A = np.array([x[a, w] for x in o]); M, F, K = A.shape[0], A.shape[1], A.shape[2]; ch = {"fixed (angle, Euclidean)": np.full((M, K), 2), "own": A[..., 0].argmax(1), "others": np.array([[np.delete(A[:, :, k, 0], m, 0).mean(0).argmax() for k in range(K)] for m in range(M)])}
            for c, J in ch.items(): B = np.array([[A[m, J[m, k], k, 1:] for k in range(K)] for m in range(M)]); res[f"{a}, {w}, form: {c}"] = dict(zip(N, [round(float(x), 4) for x in B.mean((0, 1))])) | {"by model, newer inputs, all pairs": dict(zip(MS, [round(float(x), 3) for x in B[..., 1].mean(1)])), "forms chosen": np.bincount(J.ravel(), minlength=4).tolist()}
    (R / "results/t1/checks/equal_forms.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items(): print(f"{k:48s}", [v[n] for n in N], v["forms chosen"])
