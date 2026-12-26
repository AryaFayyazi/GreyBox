"""What the first-order theory leaves open, measured on eight open models (stored data, 1,440 test inputs, 88 questions, the layer of the main text). Exploratory.
 (1) saturation: share of the answers whose probability of "yes" lies outside [.05, .95] and [.01, .99];
 (2) local or global: agreement (Spearman) of the GreyBox distance with the true one inside each third of the true distances, and the share of triplets ordered correctly by the gap of the two true distances.
-> results/t1/checks/theory_limits.json"""
import importlib.util, json  # noqa: E401
from pathlib import Path
import numpy as np
from multiprocessing import get_context
R = Path(__file__).resolve().parents[1]; s = importlib.util.spec_from_file_location("a", R / "scripts/315_all_readers.py"); a = importlib.util.module_from_spec(s); s.loader.exec_module(a); g = a.g; L = json.loads((R / "results/t1/slice_of_state.json").read_text())
def one(m):
    from scipy.stats import spearmanr
    H, ly, *_ = g.hidden(m); k = list(ly).index(L[m]["layer"]); y = np.load(a.O / f"real8/{m}.npz")["y"]; T = 2 * np.arcsin(np.sqrt(((y == 1).sum(-1) + .375) / ((y >= 0).sum(-1) + .75))); P = PX[m][a.TE]
    dg, dt = a.eu(T), g.cos_dist(H[a.TE][:, k]); dg = dg if dg.ndim == 1 else dg[np.triu_indices(len(a.TE), 1)]; Dt = dt if dt.ndim == 2 else None; iu = np.triu_indices(len(a.TE), 1); t = Dt[iu]; q = np.quantile(t, [1 / 3, 2 / 3]); b = np.digitize(t, q); rng = np.random.default_rng(3530)
    i, j = rng.integers(0, len(t), (2, 400000)); gap = np.abs(np.argsort(np.argsort(t))[i] - np.argsort(np.argsort(t))[j]) / len(t); ok = np.where(dg[i] == dg[j], .5, (dg[i] > dg[j]) == (t[i] > t[j])); e = [0, .05, .1, .25, .5, 1.01]
    return m, {"outside [.05,.95]": float(((P < .05) | (P > .95)).mean()), "outside [.01,.99]": float(((P < .01) | (P > .99)).mean()), "rho": float(spearmanr(dg, t)[0]), "rho in thirds of the true distance": [float(spearmanr(dg[b == z], t[b == z])[0]) for z in range(3)], "pairs of distances ordered correctly, by gap of rank": {f"{e[z]}-{min(e[z + 1], 1)}": float(ok[(gap >= e[z]) & (gap < e[z + 1])].mean()) for z in range(5)}}
if __name__ == "__main__":
    PX = {m: np.asarray(g.p_yes(m)[0], float) for m in g.MODELS}
    print({m: v.shape for m, v in PX.items()})
    with get_context("fork").Pool(8) as p: o = dict(p.map(one, list(g.MODELS), chunksize=1))
    f = lambda k: np.mean([v[k] for v in o.values()], 0); K = list(o.values())[0]; mean = {k: (np.round(f(k), 4).tolist() if not isinstance(K[k], dict) else {z: round(float(np.mean([v[k][z] for v in o.values()])), 4) for z in K[k]}) for k in K}
    (R / "results/t1/checks/theory_limits.json").write_text(json.dumps({"mean": mean, "models": o}, indent=1)); print(json.dumps(mean, indent=1))
