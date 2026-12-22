#!/usr/bin/env python
"""Checks asked for by an outside reader of the draft (exploratory: stored data, test inputs already used). No new model output.
  python scripts/289_geometry_checks_exploratory.py part=<name>   -> results/t1/checks/<name>.json
matrix   answers of model a against hidden states of model b (8 x 8), on both input sets; the same after the shared part is removed with SYMMETRIC controls
kinds    agreement inside each kind alone, macro mean; and without the questions that name a kind
knn      nearest-neighbour recall
coords   coordinate (hard label, share, log odds, angle, angle - noise, split) x number of sampled answers
blind    how much of the hidden state the angles determine, and the conditioning of the slice
readers  which answers: own angles, own hard answers, another model's answers (as in question embeddings), another model's state
"""
import importlib.util, itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); OUT = R / "results/t1/checks"
sp = importlib.util.spec_from_file_location("g", R / "scripts/129_infogeom.py"); g = importlib.util.module_from_spec(sp); sp.loader.exec_module(g)
part = dict(a.split("=") for a in sys.argv[1:])["part"]; M = g.MODELS; n = len(M); f = lambda x: round(float(x), 4)
C = g.contexts(); dev = np.where(C.split.values == "dev")[0]; te = np.where(C.split.values == "confirm")[0]; sel = np.random.default_rng(0).choice(dev, 1000, replace=False)
G6 = Path("/data/models/graybox_ws/outputs/g6"); SE = Path("/data/models/graybox_ws/outputs/strong_embed"); LAY = {m: g.select_layer(m, sel)[0] for m in M}
CF = pd.read_parquet(G6 / "contexts.parquet").reset_index(drop=True)
def load(S):
    """angles T, probabilities P, hidden states H (all depths), text embeddings E, kinds"""
    P, H, E = {}, {}, {}
    for m in M:
        if S == "test": p, items = g.p_yes(m); P[m] = p[te]; H[m] = g.hidden(m)[0][te]
        else:
            z = np.load(G6 / "run" / m / "psi_none.npz"); P[m] = np.clip((z["p_yes"] + 1e-6) / (z["p_yes"] + z["p_no"] + 2e-6), 0, 1); H[m] = np.load(G6 / "run" / m / "hidden_none.npz")["h"].astype(np.float64)
    t = "confirm" if S == "test" else "fresh"; E["minilm"] = {m: (np.load(g.L2 / "minilm.npy")[te] if S == "test" else np.load(G6 / "run/contexts_minilm.npy")) for m in M}
    for e in ("mpnet", "qemb06"): E[e] = {m: np.load(SE / f"{t}_input_{e}.npy") for m in M}; E["r_" + e] = {m: np.load(SE / f"{t}_replies_{m}_{e}.npy") for m in M}
    return P, H, E, np.array([str(v) for v in (C.source.values[te] if S == "test" else CF["kind"].values)])
items = np.array(g.p_yes(M[0])[1]); IU = {}
def iu(N): return IU.setdefault(N, np.triu_indices(N, 1))
def rk(D): v = rankdata(D[iu(len(D))]); return (v - v.mean()) / v.std()
def rho(a, b): return float(a @ b / len(a))
dA = lambda P: np.sqrt(g.sq_dist(g.theta(P))); dH = lambda X: g.cos_dist(X.astype(np.float64))
def d8(P, seed=0, N=8): return np.sqrt(np.maximum(g.sq_dist(g.theta_sampled(np.random.default_rng(seed).binomial(N, P), N)) - 2 * P.shape[1] / (N + .5), 0))
def perm_rank(X): X = np.array(X); v = np.array([X[range(n), p].sum() for p in itertools.permutations(range(n))]); return int(1 + (v > np.trace(X) + 1e-12).sum())
def partial(x, y, Z): Q, _ = np.linalg.qr(np.stack(Z, 1)); a, b = x - Q @ (Q.T @ x), y - Q @ (Q.T @ y); return float(a @ b / np.sqrt((a @ a) * (b @ b)))
res = {"note": "exploratory; stored data", "models": M}

if part == "matrix":
    for S in ("test", "fresh"):
        P, H, E, kind = load(S); A = {m: rk(d8(P[m], 11 + i)) for i, m in enumerate(M)}; Hd = {m: rk(dH(H[m][:, LAY[m]])) for m in M}; i0, j0 = iu(len(kind)); same = rk((kind[:, None] != kind[None]).astype(float))
        X = np.array([[rho(A[a], Hd[b]) for b in M] for a in M]); HH = np.array([[rho(Hd[a], Hd[b]) for b in M] for a in M]); o = ~np.eye(n, dtype=bool); r = {"answers8_vs_hidden": X.round(4).tolist(), "hidden_vs_hidden": HH.round(4).tolist(), "own_mean": f(np.diag(X).mean()), "other_mean": f(X[o].mean()), "delta": {m: f(X[i, i] - X[i][o[i]].mean()) for i, m in enumerate(M)}, "raw_rank": perm_rank(X)}
        # shared part removed; the pair (a, b) never uses a or b as a control; the diagonal drops one further model in turn, so every cell has six models (12 vectors) of controls
        ctl = lambda ex: [v[c] for c in M if c not in ex for v in (A, Hd)] + [same]
        Y = np.zeros((n, n))
        for i, a in enumerate(M):
            for j, b in enumerate(M): Y[i, j] = partial(A[a], Hd[b], ctl((a, b))) if a != b else np.mean([partial(A[a], Hd[a], ctl((a, c))) for c in M if c != a])
            print(S, a, Y[i].round(3), flush=True)
        r |= {"residual": Y.round(4).tolist(), "residual_own": f(np.diag(Y).mean()), "residual_other": f(Y[o].mean()), "residual_rank": perm_rank(Y), "identified_row": int((Y.argmax(1) == np.arange(n)).sum()), "identified_col": int((Y.argmax(0) == np.arange(n)).sum())}
        res[S] = r; print(S, {k: v for k, v in r.items() if not isinstance(v, list)}, flush=True)
if part == "kinds":
    drop = np.array([i[0] in "TF" or i in ("I01", "I04", "I05", "E02", "E06", "E10", "P03", "P08") for i in items]); res["dropped"] = items[drop].tolist()
    for S in ("test", "fresh"):
        P, H, E, kind = load(S); r = {}
        for i, m in enumerate(M):
            D = {"greybox8": d8(P[m], 11 + i), "exact": dA(P[m]), "no_kind_questions8": d8(P[m][:, ~drop], 21 + i), **{e: dH(E[e][m]) for e in E}}; Dh = dH(H[m][:, LAY[m]]); x = {k: {"all": f(rho(rk(v), rk(Dh)))} for k, v in D.items()}
            for s in np.unique(kind):
                w = np.ix_(kind == s, kind == s); y = rk(Dh[w]); [x[k].__setitem__(s, f(rho(rk(v[w]), y))) for k, v in D.items()]
            r[m] = x; b = lambda s: max(x[e][s] for e in E); print(S, m, "all", x["greybox8"]["all"], x["no_kind_questions8"]["all"], b("all"), "| inside", {s: (x["greybox8"][s], x["no_kind_questions8"][s], b(s)) for s in np.unique(kind)}, flush=True)
        res[S] = r
if part == "knn":
    for S in ("test", "fresh"):
        P, H, E, kind = load(S); r = {}
        for i, m in enumerate(M):
            D = {"greybox8": d8(P[m], 11 + i), "exact": dA(P[m]), **{e: dH(E[e][m]) for e in E}}; Dh = dH(H[m][:, LAY[m]]); N = len(kind); x = {}
            def nn(D, k, mask=None): D = D + np.random.default_rng(5).random(D.shape) * 1e-9; np.fill_diagonal(D, np.inf); D = D if mask is None else np.where(mask, D, np.inf); return np.argpartition(D, k, 1)[:, :k]
            sm = kind[:, None] == kind[None]
            for k in (5, 10, 20, 50):
                for tag, mk in (("all", None), ("inside", sm)):
                    T = nn(Dh, k, mk); hit = np.zeros((N, N), bool); hit[np.arange(N)[:, None], T] = True; x[f"{tag}@{k}"] = {q: f(hit[np.arange(N)[:, None], nn(v, k, mk)].mean()) for q, v in D.items()} | {"chance": f(k / (N - 1) if mk is None else np.mean(k / (sm.sum(1) - 1)))}
            r[m] = x; print(S, m, {k: (v["greybox8"], max(v[e] for e in E), v["chance"]) for k, v in x.items()}, flush=True)
        res[S] = r
if part == "coords":
    P, H, E, kind = load("test")
    for i, m in enumerate(M):
        p = P[m]; h = rk(dH(H[m][:, LAY[m]])); th = g.sq_dist(g.theta(p)); ex = rk(np.sqrt(th)); u = iu(len(p)); r = {"exact_share": f(rho(rk(np.sqrt(g.sq_dist(p))), h)), "exact_angle": f(rho(ex, h)), "exact_logit": f(rho(rk(np.sqrt(g.sq_dist(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))))), h))}
        for N in (1, 2, 4, 8, 16):
            ks = [np.random.default_rng(100 * i + 10 * N + s).binomial(N, p) for s in range(2)]; mq = p.shape[1]
            F = {"majority": lambda k: ((k > N / 2) + .5 * (k == N / 2)), "share": lambda k: k / N, "smoothed share": lambda k: (k + .5) / (N + 1), "log odds": lambda k: np.log((k + .5) / (N - k + .5)), "angle": lambda k: g.theta_sampled(k, N)}; q = {}
            for nm, fn in F.items(): a, b = (g.sq_dist(fn(k).astype(float)) for k in ks); q[nm] = {"rho_hidden": f(rho(rk(a), h)), "rho_exact": f(rho(rk(a), ex)), "repeat": f(rho(rk(a), rk(b)))}
            a = g.sq_dist(g.theta_sampled(ks[0], N)); c = a - 2 * mq / (N + .5); q["angle"]["rel_error"] = f(np.abs(a[u] - th[u]).mean() / th[u].mean()); cl = np.maximum(c, 0); q["angle - noise"] = {"rho_hidden": f(rho(rk(cl), h)), "rho_exact": f(rho(rk(cl), ex)), "rel_error": f(np.abs(cl[u] - th[u]).mean() / th[u].mean()), "clipped": f((c[u] <= 0).mean())}
            if N > 1:
                z = np.random.default_rng(7 + i).hypergeometric(ks[0], N - ks[0], N // 2); A, B = g.theta_sampled(z, N // 2), g.theta_sampled(ks[0] - z, N // 2); G = A @ B.T; G = (G + G.T) / 2; dd = np.diag(G); s = dd[:, None] + dd[None] - 2 * G; q["split"] = {"rho_hidden": f(rho(rk(s), h)), "rho_exact": f(rho(rk(s), ex)), "rel_error": f(np.abs(s[u] - th[u]).mean() / th[u].mean())}
            r[str(N)] = q
        res[m] = r; print(m, r["exact_share"], r["exact_angle"], r["exact_logit"], {N: {k: v["rho_hidden"] for k, v in r[N].items()} for N in ("1", "4", "8")}, flush=True)
if part == "readers":
    P, H, E, kind = load("test"); h = {m: rk(dH(H[m][:, LAY[m]])) for m in M}; o = lambda i: [b for b in M if b != M[i]]; hard = {m: rk(np.sqrt(g.sq_dist((P[m] > .5).astype(float)))) for m in M}; one = {m: rk(np.sqrt(g.sq_dist(np.random.default_rng(3 + i).binomial(1, P[m]).astype(float)))) for i, m in enumerate(M)}; a8 = {m: rk(d8(P[m], 11 + i)) for i, m in enumerate(M)}
    for i, m in enumerate(M): res[m] = {"own angles, 8 answers": f(rho(a8[m], h[m])), "own most likely answer": f(rho(hard[m], h[m])), "own one sampled answer": f(rho(one[m], h[m])), "other model's angles, mean": f(np.mean([rho(a8[b], h[m]) for b in o(i)])), "other model's most likely answer, mean": f(np.mean([rho(hard[b], h[m]) for b in o(i)])), "gpt-oss most likely answer": f(rho(hard["gptoss20b"], h[m])), "other model's state, mean": f(np.mean([rho(h[b], h[m]) for b in o(i)])), "other model's state, best": f(max(rho(h[b], h[m]) for b in o(i)))}; print(m, res[m], flush=True)
if part == "blind":
    from sklearn.linear_model import RidgeCV
    P0 = {m: g.p_yes(m)[0] for m in M}; ST = np.hstack([np.load(g.L2 / "minilm.npy")] + [np.load(f"/tmp/claude-1006/s/741388786272/scratchpad/t5d/emb_{e}.npy") for e in ("mpnet", "qemb06")]).astype(float)
    z = lambda X: (X - X[dev].mean(0)) / (X[dev].std(0) + 1e-9); kd = pd.get_dummies(C.source).values.astype(float)
    for m in M:
        X = g.hidden(m)[0][:, LAY[m]]; X = X / np.linalg.norm(X, axis=1, keepdims=True); X = X - X[dev].mean(0); U, s, Vt = np.linalg.svd(X[dev], full_matrices=False); T = g.theta(P0[m]); tot = (X[te] ** 2).sum()
        def r2(F, Y): F = np.hstack([z(F)]); c = RidgeCV(np.logspace(-1, 6, 15)).fit(F[dev], Y[dev]); return 1 - ((Y[te] - c.predict(F[te])) ** 2).sum() / ((Y[te] - Y[dev].mean(0)) ** 2).sum()
        Z = X @ Vt[:256].T; o = {"share_of_state_in_256_pcs": f((Z[te] ** 2).sum() / tot), "state_from_kind": f(r2(kd, Z)), "state_from_text": f(r2(ST, Z)), "state_from_angles": f(r2(T, Z)), "state_from_angles_text": f(r2(np.hstack([T, ST]), Z)), "by_pc": {}}
        W = RidgeCV(np.logspace(-1, 6, 15)).fit(z(X[:, :])[dev] if False else Z[dev] / Z[dev].std(), T[dev]).coef_; Zs = Z / Z[dev].std()
        for r in (2, 4, 8, 16, 32, 64): c = np.linalg.svd(W[:, :r], compute_uv=False); o["by_pc"][str(r)] = {"variance": f((Z[te][:, :r] ** 2).sum() / tot), "r2_from_angles": f(r2(T, Z[:, :r])), "r2_from_text": f(r2(ST, Z[:, :r])), "r2_from_kind": f(r2(kd, Z[:, :r])), "smin": f(c[-1]), "smax": f(c[0]), "condition": f(c[0] / c[-1]), "rho_pc_distance": f(g.rho(np.sqrt(g.sq_dist(Z[te][:, :r])), dA(P0[m][te])))}
        res[m] = o; print(m, {k: v for k, v in o.items() if k != "by_pc"}, {r: (v["variance"], v["r2_from_angles"], v["r2_from_text"], v["condition"], v["rho_pc_distance"]) for r, v in o["by_pc"].items()}, flush=True)
if part == "partial":
    # kind held fixed, every embedding; and GreyBox joined with one embedding (sum of the two distances in rank units, equal weights, nothing tuned)
    for S in ("test", "fresh"):
        P, H, E, kind = load(S); same = rk((kind[:, None] != kind[None]).astype(float)); r = {}; N = len(kind); sm = kind[:, None] == kind[None]
        def sq(v): X = np.zeros((N, N)); X[iu(N)] = v; return X + X.T
        for i, m in enumerate(M):
            Dh = dH(H[m][:, LAY[m]]); h = rk(Dh); A = rk(d8(P[m], 11 + i)); e = {k: rk(dH(v[m])) for k, v in E.items()}; x = {"partial greybox": f(partial(A, h, [same])), **{"partial " + k: f(partial(v, h, [same])) for k, v in e.items()}, "all greybox": f(rho(A, h)), **{"all joined " + k: f(np.corrcoef(rankdata(A + v), h)[0, 1]) for k, v in e.items()}, **{"partial joined " + k: f(partial(A + v, h, [same])) for k, v in e.items()}}
            T = Dh + 1e-9 * np.random.default_rng(5).random((N, N)); np.fill_diagonal(T, np.inf)
            for k in (5, 10, 20, 50):
                hit = np.zeros((N, N), bool); hit[np.arange(N)[:, None], np.argpartition(T, k, 1)[:, :k]] = True
                for q, v in {"greybox": A, **e, **{"joined " + a: A + b for a, b in e.items()}}.items(): D = sq(v); np.fill_diagonal(D, np.inf); x[f"recall@{k} {q}"] = f(hit[np.arange(N)[:, None], np.argpartition(D, k, 1)[:, :k]].mean())
            r[m] = x; print(S, m, {k: v for k, v in x.items() if "recall" not in k}, flush=True)
        res[S] = r
if part == "depth":
    P, H, E, kind = load("test"); DV = {m: g.hidden(m)[0][sel] for m in M}; Ed = {"minilm": np.load(g.L2 / "minilm.npy")[sel]}
    for i, m in enumerate(M):
        A = rk(d8(P[m], 11 + i)); e = {k: rk(dH(v[m])) for k, v in E.items()}; hs = [rk(dH(H[m][:, j])) for j in range(6)]; res[m] = {"greybox by depth": [f(rho(A, h)) for h in hs], "best embedding by depth": [f(max(rho(v, h) for v in e.values())) for h in hs], "chosen": int(LAY[m]), "layer chosen by the embedding, best of five after the fact": f(max(max(rho(v, h) for v in e.values()) for h in hs)), "layer chosen after the fact for greybox": f(max(rho(A, h) for h in hs))}; print(m, res[m], flush=True)
(OUT / f"{part}.json").write_text(json.dumps(res, indent=1)); print("CHECK DONE", part)
