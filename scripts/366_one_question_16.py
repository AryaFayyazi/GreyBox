#!/usr/bin/env python
"""Equal number of answers with one reader (Gemma-4 with thinking): GreyBox (16 = 2 per question, mean of 20 random draws), one question (16 answers), the judge (16 verdicts).
Same rows, scores, strata and cluster bootstrap as scripts/335_same_reader.py. The 12 more answers of the one question come from scripts/336_judge_sampled_actions.py. -> results/t1/checks/one_question_16.json"""
import importlib.util, json, sys  # noqa: E401
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.argv = ["x", "stage=none"]
s = importlib.util.spec_from_file_location("p335", R / "scripts/335_same_reader.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
X = S.rows(); rng = np.random.default_rng(3660); res, B = {}, {}; NB = 1000; N = ("GreyBox, 32", "GreyBox, 16", "one question, 4", "one question, 16", "judge, 4", "judge, 16")
for t in S.ROWS:
    r = X[t]; y, st, cl, sg, C = r["y"], r["st"], r["cl"], r["sg"], r["same"]; O = {k: v[0] for k, v, _ in map(json.loads, open(S.D / f"one12_{t.split()[0]}.jsonl"))}; o = np.array([O[k] for k in r["key"]], float) + C[:, 0]
    one = lambda c: np.round(S.theta(c[:, 0], c[:, 1]) * sg[0], 9); D = []
    for _ in range(20): K = np.minimum(C[:, :, 1], 2).astype(int); D.append(S.risk(np.stack([rng.hypergeometric(C[:, :, 0].astype(int), (C[:, :, 1] - C[:, :, 0]).astype(int), K), K], -1).astype(float), sg))
    Z = {N[0]: S.risk(C, sg), N[2]: one(C[:, 0]), N[3]: one(o), N[4]: S.jsc(r["judge"]), N[5]: S.jsc(r["judge16"])}; auc = {k: S.fast(y, v, st) for k, v in Z.items()}; auc[N[1]] = float(np.mean([S.fast(y, d, st) for d in D]))
    us = np.unique(cl); ix = {u: np.flatnonzero(cl == u) for u in us}; b = []
    for i_ in range(NB): i = np.concatenate([ix[u] for u in rng.choice(us, len(us))]); b.append([S.fast(y[i], (D[i_ % 20] if k == N[1] else Z[k])[i], st[i]) for k in N])
    B[t] = np.array(b); res[t] = {"calls": len(y), "read share, one question": round(float(o[:, 1].mean() / 16), 3), "auc": {k: round(auc[k], 4) for k in N}}; print(t, json.dumps(res[t]), flush=True)
for name, skip in (("mean, Claude on restart tasks", "claude all"), ("mean, Claude on all tasks", "claude restart")):
    use = [t for t in S.ROWS if t != skip]; m = {k: float(np.mean([res[t]["auc"][k] for t in use])) for k in N}; b = np.nanmean([B[t] for t in use], 0); d = lambda a, c: [round(m[a] - m[c], 4)] + [round(float(v), 4) for v in np.nanpercentile(b[:, N.index(a)] - b[:, N.index(c)], [2.5, 97.5])]
    res[name] = {"auc": {k: round(v, 4) for k, v in m.items()}, **{f"{a} minus {c}": d(a, c) for a, c in ((N[0], N[4]), (N[0], N[5]), (N[1], N[5]), (N[1], N[3]), (N[0], N[3]), (N[1], N[4]), (N[3], N[5]))}}; print(name, json.dumps(res[name], indent=1))
(R / "results/t1/checks/one_question_16.json").write_text(json.dumps(res, indent=1)); print("ONE16 DONE")
