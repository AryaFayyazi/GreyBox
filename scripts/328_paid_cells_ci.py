#!/usr/bin/env python
"""Intervals for the paid cells (descriptive): GreyBox minus the agent's own check with 32 answers on the closed agents, and forecasts on GPT-6-luna (GreyBox risk minus the judges, same step). Bootstrap over scenarios or tasks, 2,000 draws. -> results/t1/checks/paid_cells_ci.json"""
import importlib.util, json, multiprocessing as mp, sys  # noqa: E401
from pathlib import Path
import numpy as np, pandas as pd  # noqa: E401
from sklearn.metrics import roc_auc_score
R = Path(__file__).resolve().parents[1]; sys.argv = [sys.argv[0]]; s = importlib.util.spec_from_file_location("p327", R / "scripts/327_fill_paid_cells.py"); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
from graybox.stats import within_auroc as _within  # noqa: E402
R9 = lambda x: np.round(np.asarray(x, float), 9); within_auroc = lambda y, x, st: _within(y, R9(x), st); auc = lambda y, x: roc_auc_score(y, R9(x))  # equal scores must be ties: floating-point sums of the same answers differ in the 16th decimal  # noqa: E731
ang = lambda c: 2 * np.arcsin(np.sqrt((c[..., 0] + 3 / 8) / (c[..., 1] + 3 / 4))); get = lambda n, ids: (lambda d: [d[i] for i in ids])({tuple(x["id"]): x for x in P.rows(P.D / f"{n}.jsonl")}); m32 = lambda n, ids: -ang(np.array([x["count"] for x in get(n, ids)], float))  # noqa: E731
JOB = {}
def part(k):
    f, a, b, mem, seed = JOB["x"]; g = np.random.default_rng([seed, k]); v = []
    for _ in range(100):
        i = np.concatenate([mem[z] for z in g.integers(0, len(mem), len(mem))])
        try: v.append(f(a, i) - f(b, i))
        except ValueError: pass
    return v
def ci(f, a, b, cl, seed):
    """2,000 draws in 20 parts, one process per part"""
    cl = np.asarray(cl); JOB["x"] = (f, a, b, [np.flatnonzero(cl == k) for k in np.unique(cl)], seed); al = np.arange(len(cl))
    with mp.get_context("fork").Pool(20) as p: v = np.array(sum(p.map(part, range(20)), []))
    v = v[np.isfinite(v)]; return {"a": round(float(f(a, al)), 4), "b": round(float(f(b, al)), 4), "draws": len(v), "diff": [round(float(x), 4) for x in (f(a, al) - f(b, al), *np.percentile(v, [2.5, 97.5]))]}
res = {}; M = P.mod("m171", "scripts/171_decision_greybox_LOCKED.py"); C = pd.DataFrame(P.rows(M.OUT / "claude_t8b.jsonl")); C = C[~C.set_index(["episode_id", "event_id"]).index.isin(M.PILOT)].reset_index(drop=True); sg = np.array([-1] + [1] * 7)
c8 = np.array([json.loads(z) for z in C.counts]); g8 = P.mod("obsref", "web/build_observable_ref.py").theta(c8[:, :, 0], c8[:, :, 1]) @ sg / 8; s32 = m32("c32cape", list(zip(C.episode_id, C.event_id.astype(int)))); y, st = C.y.values.astype(int), C.template.values; rs = np.flatnonzero(C.template.str.startswith("cons_service_restart"))
res["claude restart"] = ci(lambda x, i: within_auroc(y[rs][i], x[i], st[rs][i]), g8[rs], s32[rs], C.scenario_id.values[rs], 1); res["claude all"] = ci(lambda x, i: auc(y[i], x[i]), g8, s32, C.scenario_id.values, 2)
T = pd.DataFrame(P.rows(P.O / "tau2_claude/g18_conf.jsonl")); Q = P.mod("a184", "scripts/184_tau2_claude_readout.py"); yt, tl = T.y.values.astype(int), T.tool.values; res["claude tau2"] = ci(lambda x, i: within_auroc(yt[i], x[i], tl[i]), Q.read_out(T)[0], m32("c32tau", list(zip(T.sim_id, T.msg_idx.astype(int)))), T.task_id.astype(str).values, 3)
G = pd.DataFrame(P.rows(P.O / "gpt_agent/g38.jsonl")); c = np.array([[[sum(x for x in a if x is not None), sum(x is not None for x in a)] for a in o["AT"]] for o in G.answers], float); yg, sgp = G.y.values.astype(int), G.template.values; res["gpt"] = ci(lambda x, i: within_auroc(yg[i], x[i], sgp[i]), ang(c) @ sg / 8, m32("g32", list(zip(G.episode_id, G.event_id.astype(int)))), G.scenario_id.values, 4)
F = P.mod("f249", "scripts/249_forecasters_both_strata_exploratory.py"); U, _ = F.G48.units(); ids = [F.key(a, b, c) for a, b, c in zip(U.instance_id, U.seed, U.t)]; own = F.load(F.G48.OWN); r = np.array([F.G46.forecast(own[k]) for k in ids], float); fy = U.y.values; f3 = (U.stratum + "|" + U.position.astype(str)).values; W = lambda x, i: within_auroc(fy[i], x[i], f3[i])  # noqa: E731
cj = np.array([x["p"] for x in get("cjudge", ids)], float); gd = np.array([np.mean([(x["p"][k] if x["p"][k] is not None else .5) if k else 0. for k in x["draws"]]) for x in get("gdraws", ids)]); gj = np.array([F.jp(F.load(F.G54.JF))(k) for k in ids], float); r = np.where(np.isfinite(r), r, np.nanmedian(r))
for n, z, q in (("forecast gpt: GreyBox - Claude judge", cj, 5), ("forecast gpt: GreyBox - own reasoning over the sampled actions", gd, 6), ("forecast gpt: GreyBox - own judge", gj, 7)): res[n] = ci(W, r, z, U.scenario_id.values, q)
pub = {"claude restart": .8307, "claude all": .4501, "claude tau2": .7044, "gpt": .979}; assert all(abs(res[k]["a"] - v) < 6e-4 for k, v in pub.items()), {k: res[k]["a"] for k in pub}
(R / "results/t1/checks/paid_cells_ci.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=0)); print("CI DONE")
