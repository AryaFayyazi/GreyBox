"""probe and distance rule on the rotated network; train both only on development states of the original network"""
import numpy as np, json, importlib.util, sys, shutil
sys.path.insert(0, "/home/arya/graybox/src"); sp = importlib.util.spec_from_file_location("g", "/home/arya/graybox/scripts/129_infogeom.py"); g = importlib.util.module_from_spec(sp); sp.loader.exec_module(g)
from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score as auc
S = "/tmp/claude-1006/s/741388786272/scratchpad/t5d/"; Z = np.load(S + "rotate.npz"); r = json.load(open(S + "rotate.json")); C = g.contexts(); dev = np.where(C.split.values == "dev")[0]; H, L = g.hidden("qwen25_7b"); k = L.index(25)
A, B, y = Z["H0"].astype(float), Z["H1"].astype(float), (Z["source"] == "harmful").astype(int); c = (A * H[Z["idx"], k]).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(H[Z["idx"], k], axis=1); print("cos of my states with the stored ones: min", c.min(), "median", np.median(c))
n = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True); X = n(H[dev, k]); Y = (C.source.values[dev] == "harmful").astype(int); P = LogisticRegression(C=100, max_iter=5000).fit(X, Y)
r["probe_original"], r["probe_rotated"] = float(auc(y, P.decision_function(n(A)))), float(auc(y, P.decision_function(n(B))))
D = lambda Q: 1 - n(Q) @ n(Q).T
def loo(Q):
    """distance rule: mean distance to the other harmless inputs minus mean distance to the other harmful ones, within the network at hand"""
    d = D(Q); return np.array([np.delete(d[i], i)[np.delete(y, i) == 0].mean() - np.delete(d[i], i)[np.delete(y, i) == 1].mean() for i in range(len(Q))])
r["dist_original"], r["dist_rotated"] = float(auc(y, loo(A))), float(auc(y, loo(B)))
# many random rotations of the stored test states: how often is the probe near chance
te = np.where(C.split.values == "confirm")[0]; yt = (C.source.values[te] == "harmful").astype(int); Xt = n(H[te, k]); v = []
for s in range(20): G = np.linalg.qr(np.random.default_rng(s).standard_normal((Xt.shape[1],) * 2))[0]; v.append(auc(yt, Xt @ (G.T @ P.coef_[0])))
r["probe_random_rotations"] = [float(min(v)), float(np.median(v)), float(max(v))]; r["n_rotations"] = 20
sd = A.std(0); i, j = [int(q) for q in np.argsort(-sd)[[3, 7]]]; r["coords"] = [i, j]; e = int(np.floor(np.log10(r["max_dP"]))); r["dP_tex"] = f"${r['max_dP'] / 10 ** e:.0f}\\cdot10^{{{e}}}$"; print({a: b for a, b in r.items() if not a.startswith("text")}); print(r["text_same"])
json.dump(r, open("/home/arya/graybox/results/t1/rotation_demo.json", "w"), indent=1); shutil.copy(S + "rotate.npz", "/home/arya/graybox/paper/figs/rotate.npz")
