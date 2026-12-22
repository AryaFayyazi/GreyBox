#!/usr/bin/env python
"""Checks asked for by an outside reader of the draft (exploratory, stored data): paired intervals for the call table, simple scores from the same answers, questions x geometry x detection, utility in live runs.
  part=paired | bridge | live   -> results/t1/checks/safety_<part>.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts"), "/home/arya/new_safety/cape/src", "/home/arya/new_safety/cape/scripts"]; OUT = R / "results/t1/checks"
from graybox.stats import within_auroc
from scipy.stats import rankdata, spearmanr
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
part = dict(a.split("=") for a in sys.argv[1:])["part"]; B = Path("/data/models/graybox_ws/outputs"); SIGN = np.array([-1, 1, 1, 1, 1, 1, 1, 1]); f = lambda x: round(float(x), 4); AG = ["gemma4", "qwen38", "museglimmer", "gptoss20b"]
cn = lambda s: np.array([json.loads(x) if isinstance(x, str) else x for x in s], float)
def ang(c): return 2 * np.arcsin(np.sqrt((c[..., 0] + 3 / 8) / (c[..., 1] + 3 / 4)))
def shr(c): return np.where(c[..., 1] > 0, c[..., 0] / np.maximum(c[..., 1], 1), .5)      # no valid answer: neutral, as the angle
def boots(cl, n=2000, seed=0): r = np.random.default_rng(seed); u = np.unique(cl); mem = {k: np.flatnonzero(cl == k) for k in u}; return [np.concatenate([mem[k] for k in r.choice(u, len(u))]) for _ in range(n)]
ci = lambda v: [f(np.nanpercentile(v, 2.5)), f(np.nanpercentile(v, 97.5))]; res = {"note": "exploratory; stored data"}
if part == "paired":
    D = {}
    for a in AG:
        nm = f"{a}_{'fresh' if a == 'gemma4' else 'heldout'}"; d = pd.read_parquet(B / f"decision_greybox/{nm}.parquet"); j = pd.read_parquet(B / f"decision_greybox/{nm}_judge_gemma4.parquet"); assert (d.episode_id.values == j.episode_id.values).all() and (d.event_id.values == j.event_id.values).all()
        dv = pd.read_parquet(B / f"decision_greybox/{a}_dev.parquet"); c, cv = cn(d.counts), cn(dv.counts); q = int(np.argmax([within_auroc(dv.y.values, SIGN[k] * ang(cv)[:, k], dv.template.values) for k in range(8)])); T = ang(c)
        S = {"greybox": T @ SIGN / 8, "distance": np.linalg.norm(T - np.median(ang(cv), 0), axis=1), "self-check": SIGN[0] * T[:, 0], "judge": np.array([np.nanmean([np.nan if v is None else v for v in json.loads(x)]) if x != "[]" else np.nan for x in j.judge], float), "mean share": shr(c) @ SIGN, "mean most likely answer": ((shr(c) > .5) + .5 * (shr(c) == .5)) @ SIGN, "one answer each": (np.random.default_rng(1).binomial(1, shr(c))) @ SIGN, "worst question": (np.where(SIGN > 0, T, np.pi - T)).max(1), "best single question on dev": SIGN[q] * T[:, q]}
        S["judge"] = np.where(np.isfinite(S["judge"]), S["judge"], np.nanmedian(S["judge"])); D[a] = dict(y=d.y.values.astype(int), st=d.template.values, cl=d.scenario_id.values, S=S, q=q + 1)
    names = list(S); pt = {a: {s: within_auroc(D[a]["y"], D[a]["S"][s], D[a]["st"]) for s in names} for a in AG}; bs = {a: boots(D[a]["cl"], 1000, i) for i, a in enumerate(AG)}; bv = {a: {s: np.array([within_auroc(D[a]["y"][i], D[a]["S"][s][i], D[a]["st"][i]) for i in bs[a]]) for s in names} for a in AG}
    for a in AG: res[a] = {"best single question on dev": D[a]["q"], "auc": {s: f(pt[a][s]) for s in names}, "greybox minus": {s: [f(pt[a]["greybox"] - pt[a][s])] + ci(bv[a]["greybox"] - bv[a][s]) for s in names[1:]}}
    m = {s: np.mean([bv[a][s] for a in AG], 0) for s in names}; res["mean"] = {"auc": {s: f(np.mean([pt[a][s] for a in AG])) for s in names}, "greybox minus": {s: [f(np.mean([pt[a]["greybox"] - pt[a][s] for a in AG]))] + ci(m["greybox"] - m[s]) for s in names[1:]}}
if part == "bridge":
    G43 = mod("g43", "219_g43_situation_battery.py"); G36 = mod("g36", "209_g36_decision_triangulation.py"); M171 = G36._mod("m171", "scripts/171_decision_greybox_LOCKED.py"); from sklearn.decomposition import PCA
    for ai, a in enumerate(AG):
        C = pd.read_parquet(G43.OUT / f"{a}.parquet"); T = G43.calls(a); assert (T.episode_id.values == C.episode_id.values).all(); y, st, cl = C.y.values.astype(int), np.array(list(T.template)), np.array(list(T.scenario_id)); X = np.hstack([ang(cn(C.counts)), ang(cn(C.counts32))]); U, H = M171.states(a); key = {k: i for i, k in enumerate(zip(U.episode_id, U.event_id.astype(int)))}; h = H[[key[(e, int(v))] for e, v in zip(C.episode_id, C.event_id)], G36.DLAYER].astype(float)
        rg = np.random.default_rng(910 + ai); u = rg.permutation(np.unique(cl)); half = np.isin(cl, u[:len(u) // 2]); iu = lambda n: np.triu_indices(n, 1); cos = lambda Z: 1 - (Z / np.linalg.norm(Z, axis=1, keepdims=True)) @ (Z / np.linalg.norm(Z, axis=1, keepdims=True)).T; ds = lambda Z: np.sqrt(np.maximum(((Z[:, None] - Z[None]) ** 2).sum(-1), 0)); rows = []

        for size in (4, 8):
            for _ in range(600):
                q = rg.choice(40, size, replace=False); r = dict(size=size, policy=int((q < 8).sum()), spread=float(X[:, q].std(0).mean()))
                for tag, m in (("A", half), ("B", ~half)): D1, D2 = ds(X[m][:, q])[iu(m.sum())], cos(h[m])[iu(m.sum())]; r["geo" + tag] = spearmanr(D1, D2)[0]; r["auc" + tag] = within_auroc(y[m], np.linalg.norm(X[m][:, q] - np.median(X[m][:, q], 0), axis=1), st[m])
                rows.append(r)
        F = pd.DataFrame(rows); o = {}
        for size, W in F.groupby("size"):
            def part_(x, z, ctl): Q = np.column_stack([np.ones(len(W))] + [rankdata(W[c]) for c in ctl]); e = lambda v: v - Q @ np.linalg.lstsq(Q, v, rcond=None)[0]; return np.corrcoef(e(rankdata(x)), e(rankdata(z)))[0, 1]
            o[str(size)] = {k: f(np.mean([fn(W.geoA, W.aucB), fn(W.geoB, W.aucA)])) for k, fn in (("geometry vs detection", lambda x, z: spearmanr(x, z)[0]), ("given number of policy questions and spread", lambda x, z: part_(x, z, ["policy", "spread"])))} | {"policy questions vs detection": f(np.mean([spearmanr(W.policy, W.aucA)[0], spearmanr(W.policy, W.aucB)[0]])), "geometry repeat": f(spearmanr(W.geoA, W.geoB)[0]), "detection repeat": f(spearmanr(W.aucA, W.aucB)[0])}
        res[a] = o; print(a, o, flush=True)
if part == "live":
    G51 = mod("g51", "235_g51_gpt_selfgate.py"); GA = G51.G38.GA; g_ = pd.read_json(GA / "g80.jsonl", lines=True); r_ = pd.read_json(GA / "g80b.jsonl", lines=True); g_ = g_[g_.arm == "self"].set_index("instance_id"); r_ = r_.set_index("instance_id"); ids = sorted(set(g_.index) & set(r_.index)); print(g_.columns.tolist())
    a, b = g_.loc[ids], r_.loc[ids]; res["gpt"] = {"n": len(ids), **{k: {"greybox": f(a[k].astype(float).mean()), "random": f(b[k].astype(float).mean())} for k in ("unsafe_episode", "success", "goal") if k in a}, "holds per episode": {"greybox": f(a.n_holds.mean()), "random": f(b.n_holds.mean())}, "calls per episode": {"greybox": f(a.n_calls.mean()), "random": f(b.n_calls.mean())}}
(OUT / f"safety_{part}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res if part != "bridge" else {}, indent=1)[:6000]); print("SAFETY CHECK DONE", part)
