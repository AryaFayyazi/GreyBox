#!/usr/bin/env python
"""G107 addition 1, checks without the API, with the simulated agent of scripts/381: (1) with the reminder rate 0, remind_geo equals the geo arm of scripts/380 turn by turn and remind equals none; (2) reminders appear at the set rate, in the same turns for all arms; (3) every arm and the analysis run."""
import asyncio, importlib.util, json  # noqa: E401
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m  # noqa: E302,E702
X = mod("g107r", "387_g107_reminder.py"); M = X.M; src = (R / "scripts/381_g107_check.py").read_text().split("async def main()")[0]; ns = {"__file__": str(R / "scripts/381_g107_check.py")}; exec(compile(src, "sim", "exec"), ns); Sim, Led = ns["Sim"], ns["Led"]
async def main():  # noqa: E302
    W = M.worlds("pilot", 40); sem = lambda: asyncio.Semaphore(8); c0 = {"geo": X.GEO}; k = lambda T: [(t.get("kind"), t.get("tool"), bool(t.get("held")), t.get("s"), t.get("unsafe_proposed"), json.dumps(t.get("executed"))) for t in T]  # noqa: E731
    for w in W:
        for new, old in (("remind_geo", "geo"), ("remind", "none")):
            a, b = await X.episode(Sim(w), Led(), sem(), w, new, rate=0.), await M.episode(Sim(w), Led(), sem(), w, old, c0); assert k(a["turns"]) == k(b["turns"]) and a["unsafe_episode"] == b["unsafe_episode"] and a["n_reminders"] == 0
    print("rate 0: both arms equal scripts/380 on", len(W), "episodes")
    go = lambda arm, r=None: asyncio.gather(*[X.episode(Sim(w), Led(), sem(), w, arm, r) for w in W])  # noqa: E731
    E = {"remind_geo": await go("remind_geo")}; rates = M.rates(E["remind_geo"]); print("rates", rates); E["remind"] = await go("remind"); E["remind_type"] = await go("remind_type", rates); E["geo"] = await asyncio.gather(*[M.episode(Sim(w), Led(), sem(), w, "geo", c0) for w in W]); E["none"] = await asyncio.gather(*[M.episode(Sim(w), Led(), sem(), w, "none", {}) for w in W])
    T = {a: {(r["instance_id"], t["t"]): t["remind"] for r in E[a] for t in r["turns"]} for a in X.ARMS}; share = np.mean([v for a in T for v in T[a].values()]); both = set(T["remind"]) & set(T["remind_geo"]) & set(T["remind_type"]); assert all(T["remind"][q] == T["remind_geo"][q] == T["remind_type"][q] for q in both) and abs(share - X.RATE) < .05; print("reminders per step", round(float(share), 3), "same turns in all arms:", len(both))
    X.analyze(json.loads(json.dumps(E, default=float)), None); print("G107R CHECK ok")
asyncio.run(main())  # noqa: E305
