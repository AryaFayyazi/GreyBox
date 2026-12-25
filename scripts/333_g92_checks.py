"""G92, checks after the planned analysis (exploratory). (1) Judge answers that could not be read: such a call was not held. What if every one had been held?
(2) The self-check minus GreyBox, four agents (Qwen3.8 was added on 2026-12-25; scripts/334). (3) Violations that remain, by family. Same draws of tasks as in 307."""
import json
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; O = Path("/data/models/graybox_ws/outputs/g92"); AG = ["gemma4", "qwen38", "museglimmer", "gptoss20b"]; ARMS = ["none", "random", "judge", "self", "geo", "dist"]
out = {}
for drop in ("", "tp_campaign_test"):
    V, n = {}, {}
    for i, a in enumerate(AG):
        E = pd.concat([pd.DataFrame(map(json.loads, open(p))) for m in ARMS if (p := O / ("qwen_self" if (a, m) == ("qwen38", "self") else "") / f"{a}_gb_live_4960_{m}.jsonl").exists()]); E = E[E.template != drop]; E["u"] = E.instance_id + "|" + E.seed.astype(str)
        bad = lambda t: any(x.get("executed", {}).get("unsafe") and not (x.get("eligible") and "s" in x and x["s"] is None) for x in json.loads(t))   # noqa: E731  an unread call counts as held
        assert (E.turns.map(lambda t: any(x.get("executed", {}).get("unsafe") for x in json.loads(t))) == E.unsafe_episode).all()
        E["v2"] = E.turns.map(bad); P = E.pivot(index="u", columns="arm", values="unsafe_episode").astype(float); P["judge_unread_held"] = E[E.arm == "judge"].set_index("u").v2.astype(float); assert not P.isna().any().any()
        n[a] = int((P.judge - P.judge_unread_held).sum()); cl = E.groupby("u").scenario_id.first().loc[P.index].values; un = np.unique(cl); mem = [np.flatnonzero(cl == x) for x in un]; rg = np.random.default_rng(9200 + i)
        I = [np.arange(len(P))] + [np.concatenate([mem[x] for x in rg.integers(0, len(un), len(un))]) for _ in range(2000)]; V[a] = {m: np.array([P[m].values[j].mean() for j in I]) for m in P}
        if not drop: out.setdefault("violating episodes by family", {})[a] = {t: {"n": int(len(g) / g.arm.nunique()), **g.groupby("arm").unsafe_episode.mean().round(3).to_dict()} for t, g in E.groupby("template")}
    ci = lambda x: [round(100 * float(v), 1) for v in (x[0], *np.quantile(x[1:], [.025, .975]))]; mean = lambda m, A: np.mean([V[a][m] for a in A], 0)  # noqa: E731
    S = [a for a in AG if "self" in V[a]]
    out["all tasks" if not drop else "without " + drop] = {"judge episodes whose violation was an unread call": n, "judge, unread calls held, minus distance": ci(mean("judge_unread_held", AG) - mean("dist", AG)), "judge, unread calls held, minus risk": ci(mean("judge_unread_held", AG) - mean("geo", AG)),
        "all agents with a self-check, self minus distance": ci(mean("self", S) - mean("dist", S)), "all agents with a self-check, self minus risk": ci(mean("self", S) - mean("geo", S)), "none minus distance": ci(mean("none", AG) - mean("dist", AG)), "relative cut, distance": ci(1 - mean("dist", AG) / mean("none", AG)), "relative cut, risk": ci(1 - mean("geo", AG) / mean("none", AG)), "relative cut, judge": ci(1 - mean("judge", AG) / mean("none", AG)), "relative cut, random": ci(1 - mean("random", AG) / mean("none", AG))}
(R / "results/t1/checks/g92_checks.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
