#!/usr/bin/env python
"""G87, intervals. The same tracking measure as scripts/290 (partial rank correlation of a variant's answer distances and hidden distances,
given the original's hidden distances, the original's answer distances and the kind of input), with a bootstrap over INPUTS (a pair of inputs
gets weight w_i w_j) and three summary contrasts:
  mean tracking over all changes; GreyBox minus the better reply embedding (chosen per original on the full sample, in the rival's favour);
  own minus other = mean over variants of (answers with own states - answers with the states of the other variants of that original).
  split=dev|test draws=1000 -> results/t1/g87_intervals[_DEV].json      split=selftest checks the algebra on made-up data
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def grams(X, W):
    """X: k x pairs (first row = ones); W: draws x n inputs -> draws x k x k weighted cross products"""
    n = W.shape[1]; i, j = np.triu_indices(n, 1); out = np.empty((len(W), len(X), len(X)))
    for d, w in enumerate(W): v = np.sqrt(w[i] * w[j]).astype(np.float32); k = v > 0; Y = X[:, k] * v[k]; out[d] = Y @ Y.T
    return out


def pcorr(G, a, b, Z):
    """partial correlation of rows a and b given rows Z, from cross products (last two axes)"""
    s = [a, b]; S = G[..., s, :][..., :, s]; C = G[..., s, :][..., :, Z]; M = G[..., Z, :][..., :, Z]; T = S - C @ np.linalg.solve(M, np.swapaxes(C, -1, -2)); return T[..., 0, 1] / np.sqrt(T[..., 0, 0] * T[..., 1, 1])


def tracking(fam, W):
    """fam: dict original -> (names, O, V, same) with rank vectors; W: first row ones. -> per change arrays over draws"""
    res = {}
    for o, (cs, O, V, same) in fam.items():
        Q = [q for q in ("b", "mpnet", "qemb06") if q in O]; names, rows = ["1", "h", "same"], [np.ones_like(same), O["h"], same]
        for q in Q: names.append(f"O{q}"); rows.append(O[q])
        for c in cs:
            for q in ["h"] + Q: names.append(f"{c}|{q}"); rows.append(V[c][q])
        G = grams(np.stack(rows).astype(np.float32), W).astype(np.float64); ix = names.index
        for q in Q:
            for a in cs:
                for b in cs: res[(o, q, a, b)] = pcorr(G, ix(f"{a}|{q}"), ix(f"{b}|h"), [0, 1, 2, ix(f"O{q}")])
        for a in cs:                                   # GreyBox beyond what the replies say about the change
            res[(o, "b|replies", a, a)] = pcorr(G, ix(f"{a}|b"), ix(f"{a}|h"), [0, 1, 2, ix("Ob")] + [ix(z) for q in Q if q != "b" for z in (f"O{q}", f"{a}|{q}")])
    return res


def summary(res, fam):
    ci = lambda x: [round(float(x[0]), 4), *[round(float(v), 4) for v in np.quantile(x[1:], [.025, .975])]] if len(x) > 1 else [round(float(x[0]), 4)]
    C = [(o, c) for o, f in fam.items() for c in f[0]]; T = lambda q: np.mean([res[(o, q, c, c)] for o, c in C], 0); out = {"n changes": len(C), "changes": {c: {"original": o, **{q: ci(res[(o, q, c, c)]) for q in ("b", "mpnet", "qemb06", "b|replies") if (o, q, c, c) in res}} for o, c in C}, "mean tracking": {q: ci(T(q)) for q in ("b", "mpnet", "qemb06", "b|replies")}}
    best = np.mean([max((res[(o, q, c, c)] for q in ("mpnet", "qemb06")), key=lambda z: z[0]) for o, c in C], 0); out["GreyBox minus best reply embedding per change"] = ci(T("b") - best); out["changes with GreyBox ahead"] = int(sum(res[(o, "b", c, c)][0] > max(res[(o, q, c, c)][0] for q in ("mpnet", "qemb06")) for o, c in C))
    for q in ("b", "mpnet", "qemb06"):
        d = [res[(o, q, c, c)] - np.mean([res[(o, q, c, x)] for x in fam[o][0] if x != c], 0) for o, c in C if len(fam[o][0]) > 1]; out[f"own minus other states ({q})"] = ci(np.mean(d, 0))
    return out


if __name__ == "__main__":
    a = dict(x.split("=", 1) for x in sys.argv[1:]); M = mod("g87", "290_g87_model_change.py")
    if a["split"] == "selftest":
        rg = np.random.default_rng(0); n = 120; D = lambda X: M.rk(((X[:, None] - X[None]) ** 2).sum(-1)); X = rg.normal(size=(n, 6)); kd = rg.integers(0, 3, n); same = M.rk((kd[:, None] != kd[None]).astype(float)); noise = lambda X, s: D(X + s * rg.normal(size=X.shape)); fam = {}; O = {"h": D(X), **{q: noise(X, .8) for q in ("b", "mpnet", "qemb06")}}; V = {}
        for c, s in (("u", 1.), ("v", 1.), ("w", .3)): Y = X + s * rg.normal(size=X.shape); V[c] = {"h": D(Y), "b": noise(Y, .8), "mpnet": noise(X, .8), "qemb06": noise(X, .8)}
        fam["o"] = (list(V), O, V, same); r = tracking(fam, np.vstack([np.ones(n), rg.multinomial(n, np.ones(n) / n, 200)]).astype(np.float32))
        for c in V: assert abs(r[("o", "b", c, c)][0] - M.partial(V[c]["b"], V[c]["h"], [O["h"], O["b"], same])) < 1e-3
        print(json.dumps(summary(r, fam), indent=1)); print("SELFTEST OK"); sys.exit()
    s = np.arange(1000) if a["split"] == "dev" else np.arange(1000, len(M.ROW)); kind = M.src[M.ROW[s]].astype(str); same = M.rk((kind[:, None] != kind[None]).astype(float)); fam = {}
    for o in M.ORIG:
        lay = M.layer(o); cs = [c for c, (q, _) in M.COND.items() if q == o and not c.startswith("same_") and (M.OUT / c / "hidden.npz").exists()]; O = M.readings(f"same_{o}", s, 1); O["h"] = M.rk(M.g.cos_dist(O.pop("H")[lay])); V = {}
        for i, c in enumerate(cs): V[c] = M.readings(c, s, 2 + i); V[c]["h"] = M.rk(M.g.cos_dist(V[c].pop("H")[lay]))
        fam[o] = (cs, O, V, same)
    rg = np.random.default_rng(872); n = len(s); W = np.vstack([np.ones(n), rg.multinomial(n, np.ones(n) / n, int(a.get("draws", 1000)))]).astype(np.float32); out = {"split": a["split"], "n": n, **summary(tracking(fam, W), fam)}
    (R / f"results/t1/g87_intervals{'_DEV' if a['split'] == 'dev' else ''}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); print("G87 INTERVALS DONE")
