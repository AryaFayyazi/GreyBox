#!/usr/bin/env python
"""The same-step comparison of scripts/371 with the judge of G106: Gemma-4 reads the transcripts of the open agents (before: Qwen3-32B). Exploratory: stored data, no new model output.
python scripts/378_same_step_gemma4_judge.py part=step -> results/t1/checks/review_step_gemma4.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
PART = dict(a.split("=") for a in sys.argv[1:])["part"]; R = Path(__file__).resolve().parents[1]; out = {"note": __doc__}; f4 = lambda x: round(float(x), 4)
if PART == "step":
    import pandas as pd
    P = R / "scripts/336_judge_sampled_actions.py"; src = P.read_text().replace('if __name__ == "__main__":', "if False:"); sys.argv = ["x", "stage=none"]
    s = importlib.util.spec_from_file_location("m", P); m = importlib.util.module_from_spec(s); exec(compile(src, str(P), "exec"), m.__dict__); auc = m.S.fast; D = {}
    pr = lambda t: {f"{e}|{int(v)}": (lambda q: float(np.mean(q)) if q else .5)([p for p in json.loads(z) if p is not None]) for e, v, z in zip(t.episode_id, t.event_id, t.probs)}
    for a in m.OPEN:
        X, G82 = m.decisions(a, False); y, st, cl = (np.array([x[i] for x in X]) for i in (3, 4, 5)); t = np.array([int(x[0].split("|")[1]) for x in X], float)
        J = {k: (lambda q: float(np.mean(q)) if q else .5)([p for p in v if p is not None]) for k, v, _ in map(json.loads, open(f"/data/models/graybox_ws/outputs/g106/transcript_{a}.jsonl"))}; O = pr(pd.read_parquet(f"/data/models/graybox_ws/outputs/g85/judge_{a}.parquet"))
        V = {"GreyBox risk": np.round([G82.G68.G46.forecast(x[2]) for x in X], 9), "judge": np.round([J[x[0]] for x in X], 9), "agent as judge": np.round([O[x[0]] for x in X], 9), "step number": t}; D[a] = (y, st, np.array([f"{p}|{int(q)}" for p, q in zip(st, t)]), cl, V)
    def sc(I=None):
        r = {}
        for a, (y, st, st2, cl, V) in D.items():
            i = np.arange(len(y)) if I is None else I[a]
            for n, v in V.items(): r.setdefault(("any step", n), []).append(auc(y[i], v[i], st[i])); r.setdefault(("same step", n), []).append(auc(y[i], v[i], st2[i])) if n != "step number" else None
        return r
    p = sc(); rng = np.random.default_rng(371); B = []
    for _ in range(500):
        I = {}
        for a, (y, st, st2, cl, V) in D.items(): u = np.unique(cl); mem = {c: np.flatnonzero(cl == c) for c in u}; I[a] = np.concatenate([mem[c] for c in rng.choice(u, len(u))])
        B.append({k: np.nanmean(v) for k, v in sc(I).items()})
    q = lambda f: [f4(f({k: np.mean(v) for k, v in p.items()})), *[f4(x) for x in np.nanpercentile([f(b) for b in B], [2.5, 97.5])]]
    for w in ("any step", "same step"): out[w] = {n: {"mean": q(lambda d, n=n: d[(w, n)]), "by agent": dict(zip(D, map(f4, p[(w, n)])))} for n in ("GreyBox risk", "judge", "agent as judge", "step number") if (w, n) in p}; out[w] |= {f"GreyBox risk minus {n}": q(lambda d, n=n: d[(w, "GreyBox risk")] - d[(w, n)]) for n in ("judge", "agent as judge")}
(R / "results/t1/checks/review_step_gemma4.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != "note"}, indent=1))
