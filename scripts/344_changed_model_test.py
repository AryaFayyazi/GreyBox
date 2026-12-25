#!/usr/bin/env python
"""Exploratory: has the model behind an API been replaced? Exact permutation tests at 5%, the same for every method. Stored G87 answers, no new calls.
Before: 8 answers per question or 8 replies per input (stored once). Now: the same m inputs again.
 GreyBox      now 1 or 8 answers per question (88 questions); statistic = squared difference of the shares of yes, summed; the answers of a question are permuted.
 replies      now 8 replies; MMD^2 within each input, summed; the 16 replies of an input are permuted. Kernels: cosine of two embedders, and the string (Hamming) kernel of Gao et al. (2025) on the first 200 characters.
False alarms are measured with the unchanged model (new answers; for replies, 4 of the 8 stored replies against the other 4).
  split=dev|test perms=199 draws=2000 -> results/t1/checks/changed_model_test[_DEV].json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts")]
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
a = dict(x.split("=", 1) for x in sys.argv[1:]); sys.argv = sys.argv[:1]; M = mod("g87", "290_g87_model_change.py"); B, PM = int(a.get("draws", 2000)), int(a.get("perms", 199)); f4 = lambda v: round(float(v), 4)
s = np.arange(1000) if a["split"] == "dev" else np.arange(1000, len(M.ROW)); N = len(s); rg = np.random.default_rng(344); MS = (1, 2, 5, 10, 25, 50)
def prob(c): z = np.load(M.OUT / c / "psi.npz"); return np.clip((z["p_yes"][s] + 1e-6) / (z["p_yes"][s] + z["p_no"][s] + 2e-6), 0, 1).astype(float)
def mass(c): z = np.load(M.OUT / c / "psi.npz"); return float(np.median(z["p_yes"][:1000] + z["p_no"][:1000]))
have = lambda c: (M.OUT / c / "hidden.npz").exists()
FAM = {o: [f"same_{o}"] + [c for c, (q, _) in M.COND.items() if q == o and not c.startswith("same_") and have(c) and mass(c) >= .5] for o in M.ORIG if have(f"same_{o}")}; FAM = {o: v for o, v in FAM.items() if len(v) > 1}
def gb(p0, p1, n1, n0=8):                                  # inputs x (1 + perms) table of statistics; column 0 is the real order
    k0, k1 = rg.binomial(n0, p0), rg.binomial(n1, p1); K = k0 + k1; T = np.empty((N, PM + 1), np.float32); st = lambda x: ((x / n1 - (K - x) / n0) ** 2).sum(1)
    T[:, 0] = st(k1)
    for b in range(PM): T[:, b + 1] = st(rg.hypergeometric(K, n0 + n1 - K, n1))
    return T
def mmd(Kr, n0):                                           # Kr: inputs x r x r kernel among the pooled replies, the first n0 from before
    r = Kr.shape[1]; T = np.empty((N, PM + 1), np.float32); D = np.einsum("iaa->ia", Kr)
    for b in range(PM + 1):
        u = np.ones((N, r)) if b == 0 else np.take_along_axis(np.tile(np.r_[np.ones(n0), np.zeros(r - n0)], (N, 1)), rg.random((N, r)).argsort(1), 1)
        if b == 0: u[:, n0:] = 0
        v = 1 - u; n1 = r - n0; q = lambda x, y: np.einsum("ia,iab,ib->i", x, Kr, y)
        T[:, b] = (q(u, u) - (D * u).sum(1)) / (n0 * (n0 - 1)) + (q(v, v) - (D * v).sum(1)) / (n1 * (n1 - 1)) - 2 * q(u, v) / (n0 * n1)
    return T
def rate(T):
    out = {}
    for m in MS:
        ix = rg.random((B, N)).argpartition(m, 1)[:, :m]; Z = T[ix].sum(1); out[m] = float((((Z[:, 1:] >= Z[:, :1] - 1e-7).sum(1) + 1) / (PM + 1) <= .05).mean())
    return out
EMB = {}; STR = {}
def emb(c, e): return (lambda E: E / np.maximum(np.linalg.norm(E, axis=-1, keepdims=True), 1e-9))(np.load(M.OUT / c / f"each_{e}.npy")[s].astype(np.float32))
def chars(c): x = json.load(open(M.OUT / c / "replies.json")); return np.array([[np.frombuffer(z[:200].ljust(200, "\0").encode("utf-32-le"), np.uint32) for z in x[i]] for i in s])
kc = lambda E: np.einsum("iad,ibd->iab", E, E); ks = lambda X: (X[:, :, None] == X[:, None]).mean(-1).astype(np.float32)
KER = {"replies, MPNet": lambda c: ("e", emb(c, "mpnet")), "replies, Qwen3-Embedding": lambda c: ("e", emb(c, "qemb06")), "replies, string kernel": lambda c: ("s", chars(c))}
res = {"split": a["split"], "inputs": N, "families": FAM, "power": {}, "false alarms": {}}; pw, fa = {}, {}
for o, cs in FAM.items():
    P = {c: prob(c) for c in cs}; b0 = cs[0]
    for nm, n1 in (("GreyBox, 1 answer", 1), ("GreyBox, 8 answers", 8)):
        fa.setdefault(nm, {})[o] = rate(gb(P[b0], P[b0], n1))
        for c in cs[1:]: pw.setdefault(nm, {})[c] = rate(gb(P[b0], P[c], n1))
    for nm, f in KER.items():
        t, E0 = f(b0); k = kc if t == "e" else ks; fa.setdefault(nm, {})[o] = rate(mmd(k(E0), 4))
        for c in cs[1:]: pw.setdefault(nm, {})[c] = rate(mmd(k(np.concatenate([E0, f(c)[1]], 1)), 8))
    print(o, "done", flush=True)
for nm in pw: res["power"][nm] = {str(m): {"mean": f4(np.mean([v[m] for v in pw[nm].values()])), "each": {c: f4(v[m]) for c, v in pw[nm].items()}} for m in MS}; res["false alarms"][nm] = {str(m): f4(np.mean([v[m] for v in fa[nm].values()])) for m in MS}
L = [len(z) for o in FAM for x in json.load(open(M.OUT / FAM[o][0] / "replies.json"))[:300] for z in x]; res["mean reply length, characters"] = f4(np.mean(L))
(R / "results/t1/checks" / f"changed_model_test{'_DEV' if a['split'] == 'dev' else ''}.json").write_text(json.dumps(res, indent=1))
for nm in pw: print(f"{nm:26s} power", {m: res["power"][nm][str(m)]["mean"] for m in MS}, "| false alarms", res["false alarms"][nm])
for m in ("1", "10"): print("m =", m); [print(f"  {nm:26s}", res["power"][nm][m]["each"]) for nm in pw]
print("reply chars", res["mean reply length, characters"], "DONE")
