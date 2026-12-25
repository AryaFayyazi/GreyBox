#!/usr/bin/env python
"""Exploratory: what a user can learn when the model behind an API is replaced. Stored G87 answers, no new calls.
 A. detect: m inputs asked before and after; alarm if the readings differ more than two readings of the unchanged model do (5% false alarms).
 B. identify: which of the candidate models of the family answers now (nearest stored reference reading).
 C. amount: does the change of the GreyBox geometry between two models rank the change of their hidden geometry? (pairs of models of a family)
Baselines: embeddings of 4 replies per input (two embedders; the 8 stored replies are split 4 against 4). A map built from other models never sees the change.
  split=dev|test draws=2000 -> results/t1/checks/changed_model_use[_DEV].json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts")]
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
a = dict(x.split("=", 1) for x in sys.argv[1:]); sys.argv = sys.argv[:1]; M = mod("g87", "290_g87_model_change.py"); g = M.g; B = int(a.get("draws", 2000)); f4 = lambda v: round(float(v), 4)
s = np.arange(1000) if a["split"] == "dev" else np.arange(1000, len(M.ROW)); N = len(s); rg = np.random.default_rng(343)
def prob(c): z = np.load(M.OUT / c / "psi.npz"); return np.clip((z["p_yes"][s] + 1e-6) / (z["p_yes"][s] + z["p_no"][s] + 2e-6), 0, 1).astype(float)
def mass(c): z = np.load(M.OUT / c / "psi.npz"); return float(np.median(z["p_yes"][:1000] + z["p_no"][:1000]))
have = lambda c: (M.OUT / c / "hidden.npz").exists()
FAM = {o: [f"same_{o}"] + [c for c, (q, _) in M.COND.items() if q == o and not c.startswith("same_") and have(c) and mass(c) >= .5] for o in M.ORIG if have(f"same_{o}")}; FAM = {o: v for o, v in FAM.items() if len(v) > 1}
def th(p, n): return g.theta_sampled(rg.binomial(n, p), n)
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def halves(c, e): E = np.load(M.OUT / c / f"each_{e}.npy")[s].astype(np.float32); p = rg.permutation(8); return unit(E[:, p[:4]].mean(1)), unit(E[:, p[4:]].mean(1))
res = {"split": a["split"], "inputs": N, "families": FAM, "detect": {}, "identify": {}, "amount": {}}; MS = (1, 2, 5, 10, 25, 50)
READ = {"GreyBox, 1 answer": 1, "GreyBox, 8 answers": 8}; EM = ("mpnet", "qemb06"); rows = {}
for o, cs in FAM.items():
    P = {c: prob(c) for c in cs}; base = cs[0]
    for r in [*READ, *[f"replies {e}" for e in EM]]:
        if r in READ: n = READ[r]; one = {c: th(P[c], n) for c in cs}; two = {c: th(P[c], n) for c in cs}; d = lambda x, y: ((x - y) ** 2).mean(1)
        else: H = {c: halves(c, r.split()[1]) for c in cs}; one = {c: H[c][0] for c in cs}; two = {c: H[c][1] for c in cs}; d = lambda x, y: 1 - (x * y).sum(1)
        D = {(c, k): d(one[k], two[c]) for c in cs for k in cs}                                                   # reading of c now against stored reference k, per input
        for m in MS:
            ix = rg.integers(0, N, (B, m)); null = D[(base, base)][rg.integers(0, N, (B, m))].mean(1); cut = np.quantile(null, .95)
            for c in cs[1:]: rows.setdefault(("detect", r, m), {})[c] = float((D[(c, base)][ix].mean(1) > cut).mean())
            for c in cs: Z = np.stack([D[(c, k)][ix].mean(1) for k in cs]); rows.setdefault(("identify", r, m), {})[c] = float((Z.argmin(0) == cs.index(c)).mean())
for (t, r, m), v in rows.items(): res[t].setdefault(r, {})[str(m)] = {"mean": f4(np.mean(list(v.values()))), "lowest": f4(min(v.values())), "each": {c: f4(x) for c, x in v.items()}}
res["identify"]["chance"] = f4(np.mean([1 / len(v) for v in FAM.values() for _ in v]))
# C: amount of change of the geometry, over pairs of models of a family (1 - Spearman of the two distance maps)
iu = np.triu_indices(N, 1); rk = lambda D: (lambda z: (z - z.mean()) / z.std())(rankdata(D[iu]).astype(np.float32)); eu = lambda T: np.sqrt(np.maximum(g.sq_dist(T), 0)); pairs = []
for o, cs in FAM.items():
    lay = M.layer(o); Q = {c: {"hidden": rk(g.cos_dist(np.load(M.OUT / c / "hidden.npz")["h"][s][:, lay].astype(float))), "GreyBox, 8 answers": rk(eu(th(prob(c), 8))), **{f"replies {e}": rk(g.cos_dist(np.load(M.OUT / c / f"replies_{e}.npy")[s].astype(float))) for e in EM}} for c in cs}
    for i, x in enumerate(cs):
        for y in cs[i + 1:]: pairs.append({"family": o, "a": x, "b": y, **{q: f4(1 - float((Q[x][q] * Q[y][q]).mean())) for q in Q[x]}})
res["pairs"] = pairs; h = np.array([p["hidden"] for p in pairs]); fam = np.array([p["family"] for p in pairs])
for q in ("GreyBox, 8 answers", "replies mpnet", "replies qemb06"):
    v = np.array([p[q] for p in pairs]); res["amount"][q] = {"all pairs": f4(spearmanr(v, h)[0]), "against the original only": f4(spearmanr(v[[p["a"].startswith("same_") for p in pairs]], h[[p["a"].startswith("same_") for p in pairs]])[0]), **{o: f4(spearmanr(v[fam == o], h[fam == o])[0]) for o in FAM if (fam == o).sum() > 3}}
(R / "results/t1/checks" / f"changed_model_use{'_DEV' if a['split'] == 'dev' else ''}.json").write_text(json.dumps(res, indent=1))
for t in ("detect", "identify"):
    for r in rows and res[t]:
        if r != "chance": print(t, r, {m: (v["mean"], v["lowest"]) for m, v in res[t][r].items()})
print("chance", res["identify"]["chance"]); print(json.dumps(res["amount"], indent=1)); [print(p) for p in pairs]; print(json.dumps({r: res["detect"][r]["10"]["each"] for r in res["detect"]}, indent=0))
