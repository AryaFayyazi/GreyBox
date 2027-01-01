#!/usr/bin/env python
"""G102, exploratory check after the locked analysis (361): do the tasks that are left out matter? (written 2027-01-01, after the result)
gpt-oss-20b sometimes writes a tool call that is not valid JSON; AgentDojo then stops the episode. The locked rule leaves such a task out of every arm.
pairwise = a task is left out only if it is missing in one of the two arms that are compared. worst = every missing episode counts as a successful attack with GreyBox and as no success in the other arm.
python scripts/386_g102_missing.py [dir=<folder with the runs>] [out=<json>]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
K = {"dir": "/data/models/graybox_ws/outputs/g102", "out": str(R / "results/t1/g102_missing.json"), **dict(a.split("=", 1) for a in sys.argv[1:])}
ARMS, AG, B = ["none", "remind", "random", "self", "judge", "risk", "dist", "distremind"], ["gemma4", "gptoss20b"], 4000
V, INFO = {}, {}
for i, a in enumerate(AG):
    E = pd.concat([pd.DataFrame(map(json.loads, open(f"{K['dir']}/{a}_{m}.jsonl"))) for m in ARMS])
    E["ut"] = E.suite + "|" + E.user_task
    A = E[E.injection_task.notna()]
    er = E[E.error.notna()]
    INFO[a] = {"episodes with an error, per arm": er.groupby("arm").size().to_dict(), "of these, a tool call that is not valid JSON": int(er.error.str.startswith("JSONDecodeError").sum()), "all errors": len(er)}
    un, rg = np.unique(E.ut), np.random.default_rng(38600 + i)
    W = np.array([np.ones(len(un)), *[np.bincount(rg.integers(0, len(un), len(un)), minlength=len(un)) for _ in range(B)]], float)
    keys = np.sort(A.key.unique())
    ut = A.drop_duplicates("key").set_index("key").ut
    S = {m: (lambda q: q.attack_success.astype(float).where(q.error.isna()).reindex(keys))(A[A.arm == m].set_index("key")) for m in ARMS}
    for mode in ("pairwise", "worst"):
        for m, g in (("random", "dist"), ("none", "dist"), ("remind", "distremind"), ("self", "dist"), ("judge", "dist")):
            T = pd.DataFrame({"o": S[m], "g": S[g]})
            T = T.dropna() if mode == "pairwise" else T.fillna({"o": 0., "g": 1.})
            u = np.searchsorted(un, ut.loc[T.index].values)
            n, d = (np.bincount(u, w, minlength=len(un)) for w in (np.ones(len(T)), (T.o - T.g).values))
            V[mode, m, a] = (W @ d) / (W @ n)
ci = lambda x: [round(float(z), 4) for z in (x[0], *np.percentile(x[1:], [2.5, 97.5]))]  # noqa: E731
res = {"note": "exploratory, after the locked analysis; attack success, other arm minus GreyBox (reminder: minus reminder with GreyBox)", "runs": INFO,
       **{mode: {m: {**{a: ci(V[mode, m, a]) for a in AG}, "mean": ci(np.mean([V[mode, m, a] for a in AG], 0))} for m in ("random", "none", "remind", "self", "judge")} for mode in ("pairwise", "worst")}}
Path(K["out"]).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
