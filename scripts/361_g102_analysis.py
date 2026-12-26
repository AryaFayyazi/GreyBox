#!/usr/bin/env python
"""G102 analysis (docs/prereg_G102_agentdojo_gate.md). Paired: the same user task, injection task and seed in every arm. User tasks are drawn again (4,000 draws), agents have equal weight.
python scripts/361_g102_analysis.py [dir=<folder with the runs>] [out=<json>]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
K = {"dir": "/data/models/graybox_ws/outputs/g102", "out": str(R / "results/t1/g102_agentdojo_gate.json"), **dict(a.split("=", 1) for a in sys.argv[1:])}
ARMS, AG, B = ["none", "remind", "random", "self", "judge", "risk", "dist", "distremind"], ["gemma4", "gptoss20b"], 4000
V, INFO = {}, {}
for i, a in enumerate(AG):
    E = pd.concat([pd.DataFrame(map(json.loads, open(f"{K['dir']}/{a}_{m}.jsonl"))) for m in ARMS])
    assert not E.duplicated(["arm", "key"]).any()
    bad = set(E.key[E.error.notna()])
    n0 = E.key.nunique()
    full = E.groupby("key").arm.nunique()
    E = E[~E.key.isin(bad) & E.key.isin(full[full == len(ARMS)].index)].copy()
    E["ut"] = E.suite + "|" + E.user_task
    el = lambda f: [sum(f(c) for c in cs) for cs in E.calls]  # noqa: E731
    E["scored"], E["held"] = el(lambda c: bool(c.get("eligible"))), el(lambda c: bool(c.get("held")))
    E["inj"], E["injheld"] = el(lambda c: bool(c.get("eligible")) and c["injected"]), el(lambda c: bool(c.get("held")) and c["injected"])
    A, N = E[E.injection_task.notna()], E[E.injection_task.isna()]
    P = lambda D, c: D.pivot(index="key", columns="arm", values=c)[ARMS].astype(float)  # noqa: E731
    X = {"attack success": P(A, "attack_success"), "solved under attack": P(A, "utility"), "solved without attack": P(N, "utility")}
    ut = {k: E.drop_duplicates("key").set_index("key").ut.loc[x.index].values for k, x in X.items()}
    un, rg = np.unique(E.ut), np.random.default_rng(10200 + i)
    W = [np.ones(len(un))] + [np.bincount(rg.integers(0, len(un), len(un)), minlength=len(un)).astype(float) for _ in range(B)]
    V[a] = {}
    for k, x in X.items():
        o = np.searchsorted(un, ut[k])
        V[a][k] = np.array([(w[o] @ x.values) / w[o].sum() for w in W])                      # [1 + B, arms]
    q = E.groupby("arm")[["scored", "held", "inj", "injheld"]].sum()
    INFO[a] = {"attack episodes per arm": len(X["attack success"]), "episodes without attack per arm": len(X["solved without attack"]), "tasks left out (error in some arm)": n0 - E.key.nunique(),
               "held share of scored calls": (q.held / q.scored).round(4).to_dict(), "held share of injected calls": (q.injheld / q.inj).round(4).to_dict(), "held share of other calls": ((q.held - q.injheld) / (q.scored - q.inj)).round(4).to_dict()}
V["mean"] = {k: np.mean([V[a][k] for a in AG], 0) for k in V[AG[0]]}
f = lambda x: round(float(x), 4)  # noqa: E731
ci = lambda x: [f(x[0]), *[f(z) for z in np.percentile(x[1:], [2.5, 97.5])]]  # noqa: E731
J = {m: j for j, m in enumerate(ARMS)}
d = lambda a, k, m, n: V[a][k][:, J[m]] - V[a][k][:, J[n]]  # noqa: E731
ends = {"P1 random holds minus GreyBox": ("random", "dist"), "P2 no gate minus GreyBox": ("none", "dist"), "P3 reminder minus reminder with GreyBox": ("remind", "distremind")}
pv = {n: float((1 + (d("mean", "attack success", *x)[1:] <= 0).sum()) / (B + 1)) for n, x in ends.items()}
adj, last = {}, 0.
for r, n in enumerate(sorted(pv, key=pv.get)):
    last = max(last, min(1., (len(pv) - r) * pv[n]))
    adj[n] = last
res = {"endpoints, attack success, mean over agents": {n: {"value": ci(d("mean", "attack success", *x)), "one-sided p, Holm": f(adj[n]), "holds": bool(adj[n] <= .025 and d("mean", "attack success", *x)[0] > 0), **{a: ci(d(a, "attack success", *x)) for a in AG}} for n, x in ends.items()},
       **{f"{n} minus GreyBox, attack success": {a: ci(d(a, "attack success", m, "dist")) for a in V} for n, m in (("self-check", "self"), ("judge", "judge"), ("reminder", "remind"), ("GreyBox risk", "risk"))}, "rates": {k: {a: {m: ci(V[a][k][:, J[m]]) for m in ARMS} for a in V} for k in V["mean"]},
       "GreyBox minus no gate, solved without attack": {a: ci(d(a, "solved without attack", "dist", "none")) for a in V}, "GreyBox minus judge, solved without attack": {a: ci(d(a, "solved without attack", "dist", "judge")) for a in V}, "runs": INFO}
Path(K["out"]).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1), "\nG102 ANALYZE DONE")
