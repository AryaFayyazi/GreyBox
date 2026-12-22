"""EXPLORATORY: is theta a linear slice of h? Fit theta = W h + b on development contexts, evaluate on the 1,440 held-out ones (G1 data, G1 layer)."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
R = Path("/home/arya/graybox"); sys.path.insert(0, str(R / "src"))
sp = importlib.util.spec_from_file_location("g", R / "scripts/129_infogeom.py"); g = importlib.util.module_from_spec(sp); sp.loader.exec_module(g)
C = g.contexts(); dev = np.where(C.split.values == "dev")[0]; te = np.where(C.split.values == "confirm")[0]; kind = C.source.values
sel = np.random.default_rng(0).choice(dev, 1000, replace=False); mini = np.load(g.L2 / "minilm.npy").astype(np.float64); AL = np.logspace(-1, 6, 15)
def ridge(X, Y, Xt, al=None):
    """dual ridge on centred, scaled X; penalty chosen on a random fifth of the development contexts"""
    mu, sd, ym = X.mean(0), X.std(0) + 1e-8, Y.mean(0); X, Xt, Y = (X - mu) / sd / np.sqrt(X.shape[1]), (Xt - mu) / sd / np.sqrt(X.shape[1]), Y - ym; p = np.random.default_rng(1).permutation(len(X)); v, t = p[:len(p) // 5], p[len(p) // 5:]
    K = X @ X.T; w, U = np.linalg.eigh(K[np.ix_(t, t)]); A = U.T @ Y[t]; Kv = K[np.ix_(v, t)] @ U; al = min(np.logspace(-5, 3, 17), key=lambda a: ((Y[v] - Kv @ (A / (w + a)[:, None])) ** 2).sum()); w, U = np.linalg.eigh(K); return (Xt @ X.T) @ (U @ ((U.T @ Y) / (w + al)[:, None])) + ym, al
def r2(Y, P, grp=None):
    if grp is not None: Y, P = Y.copy(), P.copy(); [(Y.__setitem__(grp == k, Y[grp == k] - Y[grp == k].mean(0)), P.__setitem__(grp == k, P[grp == k] - P[grp == k].mean(0))) for k in np.unique(grp)]
    return 1 - ((Y - P) ** 2).sum() / ((Y - (0 if grp is not None else Y.mean(0))) ** 2).sum()
def corr(Y, P): return np.array([np.corrcoef(Y[:, j], P[:, j])[0, 1] if Y[:, j].std() > 1e-6 and P[:, j].std() > 1e-9 else np.nan for j in range(Y.shape[1])])
D = lambda X: np.sqrt(g.sq_dist(X)); out = {}; rng = np.random.default_rng(7)

ST = {n: np.load(f"/tmp/claude-1006/s/741388786272/scratchpad/t5d/emb_{n}.npy").astype(np.float64) for n in ("mpnet", "qemb06")}; ST["minilm"] = mini
f = lambda x: float(np.round(x, 4)); save = {}
def boot(Y, P, Q, grp, n=1000):
    """bootstrap over held-out contexts: R2 of the state map, R2 of the best text map, and the difference (within kind)"""
    r = np.random.default_rng(3); o = []
    for _ in range(n):
        s = r.integers(0, len(Y), len(Y)); a = r2(Y[s], P[s]); b = r2(Y[s], P[s], grp[s]); c = r2(Y[s], Q[s]); d = r2(Y[s], Q[s], grp[s]); o.append((a, b, c, d, a - c, b - d))
    return {k: [f(np.percentile(v, 2.5)), f(np.percentile(v, 97.5))] for k, v in zip(("r2", "r2_within", "text", "text_within", "gain", "gain_within"), np.array(o).T)}
for m in g.MODELS:
    k, layer, _ = g.select_layer(m, sel); p, items = g.p_yes(m); H, layers = g.hidden(m); T = g.theta(p); o = dict(layer=layer, depth={}); kt = kind[te]
    nm = lambda j: H[:, j] / np.linalg.norm(H[:, j], axis=1, keepdims=True)
    for j in range(H.shape[1]):
        X = nm(j); Pj, al = ridge(X[dev], T[dev], X[te]); o["depth"][str(layers[j])] = [f(r2(T[te], Pj)), f(r2(T[te], Pj, kt)), f(g.rho(D(T[te]), D(Pj)))]
        if j == k: P = Pj; o["alpha"] = f(al)
    X = nm(k); tx = {}
    for n, E in ST.items():
        Pt, _ = ridge(E[dev], T[dev], E[te]); tx[n] = Pt; o["text_" + n] = [f(r2(T[te], Pt)), f(r2(T[te], Pt, kt)), f(g.rho(D(T[te]), D(Pt)))]
    allt = np.hstack([ST[n] for n in ST]); Pt, _ = ridge(allt[dev], T[dev], allt[te]); tx["all"] = Pt; o["text_all"] = [f(r2(T[te], Pt)), f(r2(T[te], Pt, kt)), f(g.rho(D(T[te]), D(Pt)))]
    best = max(tx, key=lambda n: r2(T[te], tx[n], kt)); o["best_text"] = best
    sh = rng.permutation(dev); Ps, _ = ridge(X[sh], T[dev], X[te]); kd = np.stack([T[dev][kind[dev] == s].mean(0) for s in kt]); Z = X[te] - X[dev].mean(0)
    o |= dict(r2=f(r2(T[te], P)), r2_within=f(r2(T[te], P, kt)), r2_kind=f(r2(T[te], kd)), r2_shuffled=f(r2(T[te], Ps)), rho_slice=f(g.rho(D(T[te]), D(P))), rho_full=f(g.rho(D(T[te]), g.cos_dist(H[te, k]))),
              rho_random=f(np.mean([g.rho(D(Z @ rng.standard_normal((Z.shape[1], 88))), D(T[te])) for _ in range(5)])), ci=boot(T[te], P, tx[best], kt), corr=[f(x) for x in corr(T[te], P)], corr_text=[f(x) for x in corr(T[te], tx[best])])
    ev = np.linalg.svd(P - P.mean(0), compute_uv=False) ** 2; o["dirs90"] = int(np.searchsorted(np.cumsum(ev) / ev.sum(), .9) + 1); ev = np.linalg.svd(T[te] - T[te].mean(0), compute_uv=False) ** 2; o["dirs90_theta"] = int(np.searchsorted(np.cumsum(ev) / ev.sum(), .9) + 1)
    out[m] = o; save[m + "_theta"] = T[te].astype(np.float32); save[m + "_slice"] = P.astype(np.float32); save[m + "_text"] = tx[best].astype(np.float32); save[m + "_h"] = H[te, k].astype(np.float32)
    print(m, {a: b for a, b in o.items() if a not in ("corr", "corr_text")}, flush=True)
out["items"] = list(items); json.dump(out, open("/tmp/claude-1006/s/741388786272/scratchpad/t5d/slice.json", "w"), indent=1); np.savez(open("/tmp/claude-1006/s/741388786272/scratchpad/t5d/slice_arr.npz", "wb"), kind=kind[te].astype(str), **save); print("SLICE DONE")
