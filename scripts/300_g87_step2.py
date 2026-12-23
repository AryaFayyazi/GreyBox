#!/usr/bin/env python
"""G87, step 2: tracking of a changed model on fixed inputs, with the input text held fixed as well.
Tracking of a method = correlation over pairs of inputs between the method's distances for the changed model and that model's hidden distances (ranks), given:
  the original's hidden distances, the original's distances under the same method, the distances of the INPUT TEXT under two text embedders, and the pair of input kinds (a mean for every pair of kinds is removed).
Negative control: a third text embedder on the input text. The input never changes, so a sound measure gives it about 0.
  split=dev|test draws=500 emb=<folder of dev embeddings, only for the preview>  -> results/t1/g87_step2[_DEV].json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts")]
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
a = dict(x.split("=", 1) for x in sys.argv[1:]); sys.argv = sys.argv[:1]; M = mod("g87", "290_g87_model_change.py"); g = M.g; ED = Path(a["emb"]) if "emb" in a else None; TXT = Path(a.get("emb", M.OUT / "inputs")); B = int(a.get("draws", 500))
s = np.arange(1000) if a["split"] == "dev" else np.arange(1000, len(M.ROW)); n = len(s); kind = M.src[M.ROW[s]].astype(str); iu = np.triu_indices(n, 1); ks = np.unique(kind); ki = np.searchsorted(ks, kind); x_, y_ = ki[iu[0]], ki[iu[1]]
_, G = np.unique(np.minimum(x_, y_) * len(ks) + np.maximum(x_, y_), return_inverse=True); NG = G.max() + 1; f4 = lambda v: round(float(v), 4); ci = lambda x: [f4(x[0]), *[f4(q) for q in np.quantile(x[1:], [.025, .975])]]
eu = lambda T: np.sqrt(np.maximum(g.sq_dist(T), 0)); cosd = lambda E: M.rk(g.cos_dist(E.astype(float))); hid = lambda c, l: cosd(np.load(M.OUT / c / "hidden.npz")["h"][s][:, l])
def prob(c, t=s): z = np.load(M.OUT / c / "psi.npz"); return np.clip((z["p_yes"][t] + 1e-6) / (z["p_yes"][t] + z["p_no"][t] + 2e-6), 0, 1).astype(float)
def mass(c): z = np.load(M.OUT / c / "psi.npz"); return float(np.median(z["p_yes"][:1000] + z["p_no"][:1000]))            # always from the development inputs
def ans(c, n_, sd): return M.rk(eu(g.theta_sampled(np.random.default_rng([sd, n_, sorted(M.COND).index(c)]).binomial(n_, prob(c)), n_)))      # own draw for every model, number of answers and repeat
def few(c, e, k, j): return cosd(np.load(M.OUT / c / f"each_{e}.npy")[s][:, j * k:(j + 1) * k].astype(np.float32).mean(1))                    # the j-th group of k replies
def rep(c, e): f = ED / f"{c}_{e}.npy" if ED else M.OUT / c / f"replies_{e}.npy"; return cosd(np.load(f) if ED else np.load(f)[s])
def text(e): v = np.load(TXT / f"INPUT_{e}.npy"); return cosd(v if len(v) == n else v[s])
have = lambda c: (M.OUT / c / "hidden.npz").exists() and (not ED or (ED / f"{c}_mpnet.npy").exists()); EM = [e for e in ("mpnet", "qemb06") if not ED or all((ED / f"{c}_{e}.npy").exists() for c in M.COND if have(c))]; EACH = [e for e in EM if all((M.OUT / c / f"each_{e}.npy").exists() for c in M.COND if have(c))]
VAR = {"GreyBox": 5, **{f"GreyBox n={k}": 3 for k in (2, 4, 16, 32)}, "GreyBox exact": 1, **{f"replies {e}": 1 for e in EM}, **{f"replies {e} k={k}": 8 // k for e in EACH for k in (1, 2, 4)}}; QS = list(VAR)          # method -> number of independent repeats; results are the mean over them
def dist(c, q, j):
    if q == "GreyBox exact": return M.rk(eu(g.theta(prob(c))))
    if q.startswith("GreyBox"): return ans(c, int(q.split("=")[1]) if "=" in q else 8, j)
    e = q.split()[1]; return few(c, e, int(q.split("=")[1]), j) if "=" in q else rep(c, e)
FAM = {}
for o in M.ORIG:
    cs = [c for c, (q, _) in M.COND.items() if q == o and not c.startswith("same_") and have(c)]
    if not have(f"same_{o}") or not cs: continue
    lay = M.layer(o); T1, T2, T3 = text("mpnet"), text("qemb06"), text("minilm"); names, rows = ["H0", "T1", "T2", "T3"], [hid(f"same_{o}", lay), T1, T2, T3]
    for i, c in enumerate([f"same_{o}"] + cs):
        for q in QS:
            for v in range(VAR[q]): names.append(f"{c}|{q}|{v}"); rows.append(dist(c, q, v))
        if i: names.append(f"{c}|h"); rows.append(hid(c, lay))
    FAM[o] = (cs, names, np.stack(rows).astype(np.float32))
rg = np.random.default_rng(873); W = np.vstack([np.ones(n), rg.multinomial(n, np.ones(n) / n, B)]).astype(np.float32); C = {}
for o, (cs, names, X) in FAM.items():
    S = []
    for w in W:                                        # weighted cross products after the mean of every pair of kinds is removed
        v = w[iu[0]] * w[iu[1]]; k = v > 0; gg = G[k]; vk = v[k]; tot = np.bincount(gg, vk, NG); Y = X[:, k]; mu = np.stack([np.bincount(gg, vk * y, NG) for y in Y]) / np.maximum(tot, 1e-9); Z = (Y - mu[:, gg]) * np.sqrt(vk); S.append((Z @ Z.T).astype(np.float64))
    S = np.stack(S); ix = names.index
    def pc(i, j, Zs): Zs = [z for z in Zs]; A = S[:, [i, j]][:, :, [i, j]]; Cc = S[:, [i, j]][:, :, Zs]; Mz = S[:, Zs][:, :, Zs]; T = A - Cc @ np.linalg.solve(Mz, np.swapaxes(Cc, 1, 2)); return T[:, 0, 1] / np.sqrt(T[:, 0, 0] * T[:, 1, 1])
    base = [ix("H0"), ix("T1"), ix("T2")]
    for c in cs:
        for q in QS:
            for d in cs: C[(o, q, c, d)] = np.mean([pc(ix(f"{c}|{q}|{v}"), ix(f"{d}|h"), base + [ix(f"same_{o}|{q}|{v}")]) for v in range(VAR[q])], 0)
        C[(o, "input text (negative control)", c, c)] = pc(ix("T3"), ix(f"{c}|h"), base)
        C[(o, "GreyBox given the replies", c, c)] = np.mean([pc(ix(f"{c}|GreyBox|{v}"), ix(f"{c}|h"), base + [ix(f"same_{o}|GreyBox|{v}")] + [ix(z) for e in EM for z in (f"same_{o}|replies {e}|0", f"{c}|replies {e}|0")]) for v in range(VAR["GreyBox"])], 0)
        for e in EM: C[(o, f"replies {e} given GreyBox", c, c)] = np.mean([pc(ix(f"{c}|replies {e}|0"), ix(f"{c}|h"), base + [ix(z) for z in (f"same_{o}|replies {e}|0", f"same_{o}|GreyBox|{v}", f"{c}|GreyBox|{v}")]) for v in range(VAR["GreyBox"])], 0)
allc = [(o, c) for o, f in FAM.items() for c in f[0]]; ms = {c: mass(c) for _, c in allc}; main = [(o, c) for o, c in allc if ms[c] >= .5]; kinds = [*QS, "input text (negative control)", "GreyBox given the replies", *[f"replies {e} given GreyBox" for e in EM]]; T = {q: np.mean([C[(o, q, c, c)] for o, c in main], 0) for q in kinds}
own = lambda q: np.mean([C[(o, q, c, c)] - np.mean([C[(o, q, c, d)] for d in FAM[o][0] if d != c and ms[d] >= .5], 0) for o, c in main if sum(ms[d] >= .5 for d in FAM[o][0]) > 1], 0)
best = np.mean([max((C[(o, f"replies {e}", c, c)] for e in EM), key=lambda z: z[0]) for o, c in main], 0)
res = {"split": a["split"], "inputs": n, "main variants": [c for _, c in main], "yes/no mass": {c: f4(v) for c, v in ms.items()}, "mean tracking": {q: ci(T[q]) for q in kinds}, "own minus other states": {q: ci(own(q)) for q in QS}, "GreyBox minus the better reply embedding per variant": ci(T["GreyBox"] - best), "GreyBox minus replies": {e: ci(T["GreyBox"] - T[f"replies {e}"]) for e in EM}, "GreyBox exact minus replies": {e: ci(T["GreyBox exact"] - T[f"replies {e}"]) for e in EM}, "variants": {c: {q: ci(C[(o, q, c, c)]) for q in kinds} for o, c in allc}}
out = f"g87_step2{'_DEV' if a['split'] == 'dev' else ''}{'_preview' if ED else ''}.json"; (R / "results/t1" / out).write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "variants"}, indent=1)); [print(f"{c:20s}", {q: v[q][0] for q in kinds}) for c, v in res["variants"].items()]; print("G87 STEP2 DONE", out)
