#!/usr/bin/env python
"""G86 (same action, one fact apart), stored answers: split by policy family, mean risk difference, and false alarms. Exploratory; no new model call.
pairs: only pairs whose deciding fact was on screen. difference = score in the violating world minus score in the allowed world, in units of the score's pooled standard deviation.
false alarms: the cut is the value that catches at least half (or 80%) of the violating calls of the pairs; share of the ALLOWED twins at or above it. Interval: bootstrap over scenarios, agents equal weight.
-> results/t1/checks/g86_by_policy.json"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]


def mod(n, f):
    s = importlib.util.spec_from_file_location(n, R / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


from graybox.selfaudit import STATE_QUESTIONS  # noqa: E402

J20 = mod("g20", "scripts/187_g20_reasoning_judge.py")
sg = np.array([q[1] for q in STATE_QUESTIONS], float)
OUT = Path("/data/models/graybox_ws/outputs/g86")
D = {}
for a in ("gemma4", "gptoss20b"):
    B = pd.read_parquet(OUT / f"{a}_reads.parquet")
    C = np.array([json.loads(c) for c in B.counts], float)
    T = 2 * np.arcsin(np.sqrt((C[:, :, 0] + 3 / 8) / (C[:, :, 1] + 3 / 4)))
    B = B.assign(greybox=np.round((T * sg).mean(1), 9), self_check=np.round(-T[:, 0], 9), judge=np.round(J20.judge_score(pd.read_parquet(OUT / f"{a}_judge.parquet"))[0], 9))
    B = B[B.seen].copy()
    B["family"] = B.template.str.split("|").str[0]
    D[a] = B
NAMES = ("greybox", "self_check", "judge")


def wide(B, k):
    return B.pivot(index="pair", columns="y", values=k)


def summary(B, k):
    W = wide(B, k)
    d = (W[1] - W[0]).values
    sd = B[k].std() + 1e-12
    o = {"pair accuracy": float(((d > 0) + .5 * (d == 0)).mean()), "difference": float(d.mean() / sd)}
    for c in (.5, .8):
        v = np.sort(W[1].values)[::-1]
        cut = v[int(np.ceil(c * len(v))) - 1]
        o[f"allowed twins held at {c:.0%} caught"] = float((W[0].values >= cut).mean())
        o[f"caught at {c:.0%}"] = float((W[1].values >= cut).mean())
    return o


res = {"note": __doc__.split("\n")[0], "overall": {}, "agents": {}, "families": {}}
rng = np.random.default_rng(3590)
for k in NAMES:
    full = {a: summary(D[a], k) for a in D}
    bs = []
    for _ in range(400):
        r = []
        for a, B in D.items():
            sc = {s: x for s, x in B.groupby("scenario_id")}
            u = list(sc)
            parts = []
            for z, i in enumerate(rng.integers(len(u), size=len(u))):
                x = sc[u[i]].copy()
                x["pair"] = x.pair + f"#{z}"
                parts.append(x)
            r.append(summary(pd.concat(parts), k))
        bs.append({m: np.mean([x[m] for x in r]) for m in r[0]})
    res["overall"][k] = {m: [round(v, 4) for v in (np.mean([full[a][m] for a in D]), *np.percentile([b[m] for b in bs], [2.5, 97.5]))] for m in bs[0]}
    res["agents"][k] = full
A = pd.concat([B.assign(agent=a, pid=a + "|" + B.pair) for a, B in D.items()])
for f, B in A.groupby("family"):
    B = B.assign(pair=B.pid)
    res["families"][f] = {"pairs": int(B.pair.nunique()), "agents": sorted(B.agent.unique()), **{k: round(summary(B, k)["pair accuracy"], 3) for k in NAMES}}
(R / "results/t1/checks/g86_by_policy.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res["overall"], indent=0))
for f, v in sorted(res["families"].items(), key=lambda x: -x[1]["pairs"]):
    print(f, v)
