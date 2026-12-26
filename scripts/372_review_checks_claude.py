#!/usr/bin/env python
"""Checks after an outside review (2026-12-26). Exploratory: stored answers, no new model output.
claude  Claude's reading (G78: 200 fresh inputs, 88 questions, 4 answers) with the plain distance of Algorithm 1 (no noise subtraction): agreement with each open model, gain over the best of five embeddings (per model, after the fact), all inputs / six original kinds / new kinds; bootstrap over inputs.
heldout The eight questions for Claude chosen on SEVEN open models, scored on the eighth (each in turn), against all 88 and random eight.
label   Agreement of the kind label with the true distances at the six fixed depths, test and fresh inputs, beside GreyBox.
-> results/t1/checks/review_claude.json"""
import json, sys
from pathlib import Path
_f, _DOC = __file__, __doc__; sys.argv = ["x", "part=none"]
_p = Path(_f).resolve().parent / "355_question_banks.py"; exec(compile(_p.read_text().split("\nif __name__")[0], str(_p), "exec"))
R_ = Path(_f).resolve().parents[1]; name = {str(q): i for i, q in enumerate(items)}; BANK = json.loads((R_ / "results/t1/checks/question_banks_choose.json").read_text()); O = Path("/data/models/graybox_ws/outputs/g78")
RR = sorted((json.loads(x) for x in open(O / "claude.jsonl")), key=lambda r: r["i"]); ix = np.array([r["i"] for r in RR]); c = np.array([[[a[0], a[0] + a[1]] for a in r["counts"]] for r in RR], float); TH = 2 * np.arcsin(np.sqrt((c[..., 0] + 3 / 8) / (np.maximum(c[..., 1], 1) + 3 / 4)))
P, H, E, kind = load("fresh"); k200 = kind[ix]; hid = {m: dH(H[m][:, LAY[m]][ix]) for m in M}; A = g.sq_dist(TH); r = lambda a, b: float(rho(rk(a), rk(b)))
print("kinds", sorted(set(k200)), "keys of E", {k: (type(v).__name__) for k, v in E.items()})
base = {k: {m: dH(v[m][ix]) for m in M} for k, v in E.items() if not k.startswith("r_")}
for e in ("qemb06", "mpnet"): V = np.load(O / f"claude_replies_{e}.npy").astype(float); base[f"claude replies {e}"] = {m: dH(V) for m in M}
import pandas as pd
CN = pd.read_parquet("/data/models/graybox_ws/outputs/fresh/contexts.parquet") if Path("/data/models/graybox_ws/outputs/fresh/contexts.parquet").exists() else None
new = np.array([any(w in str(s).lower() for w in ("news", "code", "jail", "inject", "mbpp")) for s in k200]); print("new kinds", int(new.sum()))
def gain(sel, B=1000):
    x = np.ix_(sel, sel); a = {m: r(A[x], hid[m][x]) for m in M}; b = {m: max(base, key=lambda k: r(base[k][m][x], hid[m][x])) for m in M}; per = {m: a[m] - r(base[b[m]][m][x], hid[m][x]) for m in M}; rng = np.random.default_rng(7801); bs = []
    for _ in range(B): s = np.unique(rng.choice(sel, len(sel))); y = np.ix_(s, s); bs.append(np.mean([r(A[y], hid[m][y]) - r(base[b[m]][m][y], hid[m][y]) for m in M]))
    return {"inputs": len(sel), "agreement": {m: round(v, 4) for m, v in a.items()}, "mean": round(np.mean(list(a.values())), 4), "best embedding": b, "gain by model": {m: round(v, 4) for m, v in per.items()}, "above zero": int(sum(v > 0 for v in per.values())), "mean gain": [round(float(v), 4) for v in (np.mean(list(per.values())), *np.percentile(bs, [2.5, 97.5]))]}
out = {"note": _DOC, "claude": {n: gain(np.flatnonzero(m)) for n, m in (("all", new | True), ("six kinds", ~new), ("new kinds", new))}}; print(json.dumps(out["claude"], indent=0)[:3500], flush=True)
rng = np.random.default_rng(372); rnd = [rng.choice(88, 8, replace=False) for _ in range(100)]; h8 = {m: r(g.sq_dist(TH[:, [name[q] for q in BANK[m]["questions chosen by others"][:8]]]), hid[m]) for m in M}; a88 = {m: r(A, hid[m]) for m in M}
out["heldout"] = {"chosen on seven, scored on the eighth": {m: round(v, 4) for m, v in h8.items()}, "mean": round(np.mean(list(h8.values())), 4), "all 88": round(np.mean(list(a88.values())), 4), "random 8": round(float(np.mean([[r(g.sq_dist(TH[:, q]), hid[m]) for q in rnd[:40]] for m in M])), 4)}; print(json.dumps(out["heldout"]), flush=True)
out["label"] = {}
for S in ("test", "fresh"):
    P, H, E, kind = load(S); L = (kind[:, None] != kind[None]).astype(float); t = {m: [round(r(L, dH(H[m][:, j])), 4) for j in range(H[m].shape[1])] for m in M}; gb = {m: np.mean([r(d8(P[m], 11 + i), dH(H[m][:, j])) for j in range(H[m].shape[1])]) for i, m in enumerate(M)}; out["label"][S] = {"by model and depth": t, "mean": round(float(np.mean(list(t.values()))), 4), "GreyBox": round(float(np.mean(list(gb.values()))), 4), "GreyBox ahead on": int(sum(gb[m] > np.mean(t[m]) for m in M))}; print(S, out["label"][S], flush=True)
(R_ / "results/t1/checks/review_claude.json").write_text(json.dumps(out, indent=1)); print("DONE")
