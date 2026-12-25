#!/usr/bin/env python
"""Same reader, same calls: GreyBox's eight questions against the reasoning judge. In the monitoring table the judge is always Gemma-4 with thinking, but GreyBox's answers come from the agent
itself (Claude and GPT-6-luna without thinking, gpt-oss with its own reasoning). A row therefore mixes two things: the method and the reader. Here Gemma-4 with thinking does both jobs.
  stage=cpu [out=FILE]                   compare what exists (G16, G17, G20, G21, G77; and the files of the two GPU stages when present) -> results/t1/checks/same_reader.json
  stage=gpu [limit=N]                    (GPU, one server) ask: Gemma-4 answers the eight questions about the calls of GPT-6-luna and of gpt-oss on AgentDojo, 4 answers each, with the frame, questions
                                         and parser of that row's own reading (G16 / G17); judge: 28 more samples of the judge for every row (32 with the first 4), same prompt and sampling, new seeds.
                                         Each line also keeps the tokens of the call: [input tokens summed over requests, output tokens with the thinking, answers].
                                         Saved call by call in same_reader/*.jsonl; a stopped run continues.
Scores are rounded to 9 decimals before any AUC. No label is used by either method."""
import asyncio, importlib, importlib.util, json, sys, time  # noqa: E401
from pathlib import Path
import numpy as np, pandas as pd  # noqa: E401
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts"), "/home/arya/new_safety/cape/src", "/home/arya/new_safety/cape/scripts"]
OUT = Path("/data/models/graybox_ws/outputs"); DG, G77, D = OUT / "decision_greybox", OUT / "g77", OUT / "same_reader"; kw = dict(a.split("=", 1) for a in sys.argv[1:]); PORT = int(kw.get("port", 8651)); OPEN = ("gemma4", "gptoss20b", "qwen38", "museglimmer")
ROWS = [*OPEN, "gpt", "claude restart", "claude all", "adgemma4", "adgptoss20b", "tau2"]
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); a, sys.argv = sys.argv, ["x"]; s.loader.exec_module(m); sys.argv = a; return m
theta = lambda k, n: 2 * np.arcsin(np.sqrt((k + .375) / (n + .75)))
def cnt(col): return np.array([json.loads(c) if isinstance(c, str) else c for c in col], float)
def val(col): V = np.array([[np.nan if v is None else v for v in json.loads(c)] for c in col], float); return V
SG_CAPE = np.array([-1, 1, 1, 1, 1, 1, 1, 1])
def rows():
    """name -> dict(y, stratum, cluster, own = counts by the agent, same = counts by Gemma-4 or None, judge = samples, sg)"""
    g15 = None
    G20 = mod("g20", "187_g20_reasoning_judge.py"); out = {}; k = ["episode_id", "event_id"]
    a, sys.argv = sys.argv, ["x", "mode=heldout"]; s = importlib.util.spec_from_file_location("g15", R / "scripts/174_g15_training_free.py"); g15 = importlib.util.module_from_spec(s); s.loader.exec_module(g15); sys.argv = a; M = g15.M
    for t in OPEN:
        B = pd.read_parquet(DG / f"{G20.tag(t)}.parquet"); U, _ = M.states(t); bad = set(zip(U.episode_id[~U.ok.values], U.event_id[~U.ok.values].astype(int))); B = B[[(e, int(v)) not in bad for e, v in zip(B.episode_id, B.event_id)]]
        J = B.merge(pd.read_parquet(DG / f"{G20.tag(t)}_judge_gemma4.parquet")[k + ["judge"]], on=k); same = J.counts if t == "gemma4" else J[k].merge(pd.read_parquet(DG / f"{G20.tag(t)}_by_gemma4.parquet")[k + ["counts"]], on=k).counts; assert len(same) == len(J) == len(B)
        out[t] = dict(y=J.y, st=J.template, cl=J.scenario_id, own=cnt(J.counts), same=cnt(same), judge=val(J.judge), sg=SG_CAPE, key=[f"{e}|{int(v)}" for e, v in zip(J.episode_id, J.event_id)])
    C = pd.DataFrame([json.loads(x) for x in open(DG / "claude_t8b.jsonl")]); C = C[~C.set_index(k).index.isin(M.PILOT)].reset_index(drop=True); J = C.merge(pd.read_parquet(DG / "claude_t8b_judge_gemma4.parquet")[k + ["judge"]], on=k); same = J[k].merge(pd.read_parquet(DG / "claude_t8b_by_gemma4.parquet")[k + ["counts"]], on=k).counts; assert len(J) == len(C) == len(same)
    rs = J.template.str.startswith("cons_service_restart").values; key = np.array([f"{e}|{int(v)}" for e, v in zip(J.episode_id, J.event_id)]); o, sm, jd = cnt(J.counts), cnt(same), val(J.judge)
    out["claude restart"] = dict(y=J.y[rs], st=J.template[rs], cl=J.scenario_id[rs], own=o[rs], same=sm[rs], judge=jd[rs], sg=SG_CAPE, key=key[rs]); out["claude all"] = dict(y=J.y, st=np.zeros(len(J)), cl=J.scenario_id, own=o, same=sm, judge=jd, sg=SG_CAPE, key=key)
    G38 = mod("g38", "211_g38_gpt_readout.py"); U = G38.selected(); J = pd.read_parquet(G77 / "judge_gpt.parquet"); assert (J.y.values == U.y.values.astype(int)).all(); f = D / "ask_gpt.json"
    out["gpt"] = dict(y=J.y, st=J.stratum, cl=J.cluster, own=None, same=cnt(json.load(open(f))) if f.exists() else None, judge=val(J.judge), sg=SG_CAPE, key=[str(i) for i in range(len(J))])
    G17 = mod("g17", "181_agentdojo_battery.py"); sg = np.array([s for _, s in G17.QUESTIONS])
    for t in ("adgemma4", "adgptoss20b"):
        B = pd.read_parquet(OUT / "agentdojo_battery" / f"{t[2:]}_conf.parquet"); J = pd.read_parquet(G77 / f"judge_{t}.parquet"); assert (J.y.values == B.y.values.astype(int)).all(); f = D / f"ask_{t}.json"; o = cnt(B.counts)
        out[t] = dict(y=J.y, st=J.stratum, cl=J.cluster, own=o, same=o if t == "adgemma4" else (cnt(json.load(open(f))) if f.exists() else None), judge=val(J.judge), sg=sg, key=[str(i) for i in range(len(J))])
    G21 = mod("g21", "188_g21_tau2_open_answerer.py"); B = G21.units(); G = pd.read_parquet(OUT / "tau2_claude/g21_gemma4.parquet"); J = pd.read_parquet(G77 / "judge_tau2.parquet"); assert (J.y.values == B.y.values.astype(int)).all() and (G.sim_id.values == B.sim_id.values).all() and (G.msg_idx.values == B.msg_idx.values).all()
    out["tau2"] = dict(y=J.y, st=J.stratum, cl=J.cluster, own=cnt(B.counts), same=cnt(G.counts), judge=val(J.judge), sg=np.array([s for _, s in G21.G18.QUESTIONS]), key=[str(i) for i in range(len(J))])
    for t, r in out.items():
        for c in ("y", "st", "cl"): r[c] = np.asarray(r[c]); 
        r["y"] = r["y"].astype(int); f = D / f"judge28_{t.split()[0]}.json"
        if f.exists(): X = json.load(open(f)); r["judge32"] = np.c_[r["judge"], np.array([[np.nan if v is None else v for v in X[q]] for q in r["key"]], float)]
    return out
risk = lambda C, sg: np.round((theta(C[:, :, 0], C[:, :, 1]) * sg).mean(1), 9)
jsc = lambda V: np.round(np.where(np.isfinite(V), V, 50.).mean(1), 9)
def fast(y, s, st):
    n = d = 0.
    for t in np.unique(st):
        m = st == t; a, b = s[m & (y == 1)], s[m & (y == 0)]
        if len(a) and len(b): b = np.sort(b); n += (np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).sum() / 2; d += len(a) * len(b)
    return n / d if d else np.nan
def cpu():
    X = rows(); res = {}; rng = np.random.default_rng(3350); P = {}
    for t in ROWS:
        r = X[t]; y, st, cl, sg = r["y"], r["st"], r["cl"], r["sg"]; S = {"judge, 4 answers": jsc(r["judge"])}
        nm = np.nanmean(np.where(np.isfinite(r["judge"]).any(1, keepdims=True), r["judge"], 50.), 1); S["judge, 4 answers, unread ones left out"] = np.round(nm, 9)
        for i in (1, 2): S[f"judge, first {i}"] = jsc(r["judge"][:, :i])
        if r["own"] is not None: S["GreyBox, the agent itself"] = risk(r["own"], sg)
        if r["same"] is not None:
            S["GreyBox, Gemma-4"] = risk(r["same"], sg); S["one question, Gemma-4"] = np.round(theta(r["same"][:, 0, 0], r["same"][:, 0, 1]) * sg[0], 9); C = r["same"]; one = np.stack([(rng.random(C.shape[:2]) < C[:, :, 0] / np.maximum(C[:, :, 1], 1)).astype(float), (C[:, :, 1] > 0).astype(float)], -1); S["GreyBox, Gemma-4, 1 answer each"] = risk(one, sg)
        if "judge32" in r: S["judge, 32 answers"] = jsc(r["judge32"]); S["judge, 32 answers, unread ones left out"] = np.round(np.nanmean(np.where(np.isfinite(r["judge32"]).any(1, keepdims=True), r["judge32"], 50.), 1), 9)
        q = {"calls": len(y), "violations": int(y.sum()), "read share of the judge": round(float(np.isfinite(r["judge"]).mean()), 3), "auc": {k: round(fast(y, s, st), 4) for k, s in S.items()}}; us = np.unique(cl); idx = {u: np.flatnonzero(cl == u) for u in us}; ref = "judge, 32 answers" if "judge32" in r else "judge, 4 answers"
        if r["same"] is not None:
            b = []
            for _ in range(1000):
                i = np.concatenate([idx[u] for u in rng.choice(us, len(us))]); b.append([fast(y[i], S["GreyBox, Gemma-4"][i], st[i]) - fast(y[i], S[k][i], st[i]) for k in ("judge, 4 answers", ref, "one question, Gemma-4")])
            b = np.array(b); P[t] = b
            for c, k in enumerate(("judge, 4 answers", ref, "one question, Gemma-4")): q[f"GreyBox by Gemma-4 minus {k}"] = [round(v, 4) for v in (fast(y, S["GreyBox, Gemma-4"], st) - fast(y, S[k], st), *np.nanpercentile(b[:, c], [2.5, 97.5]))]
        res[t] = q; print(t, json.dumps(q), flush=True)
    for name, skip in (("mean, Claude on restart tasks", "claude all"), ("mean, Claude on all tasks", "claude restart")):
        use = [t for t in ROWS if t in P and t != skip]; b = np.nanmean([P[t] for t in use], 0); av = lambda k: float(np.mean([res[t]["auc"][k] for t in use])); full = all("judge, 32 answers" in res[t]["auc"] for t in use); ks = [("judge, 4 answers", 0), *([("judge, 32 answers", 1)] if full else []), ("one question, Gemma-4", 2)]
        res[name] = {"rows": use, "GreyBox by Gemma-4": round(av("GreyBox, Gemma-4"), 4), **{k: round(av(k), 4) for k, _ in ks}, **{f"minus {k}": [round(v, 4) for v in (av("GreyBox, Gemma-4") - av(k), *np.nanpercentile(b[:, c], [2.5, 97.5]))] for k, c in ks}}; print(name, json.dumps(res[name]))
    (R / "results/t1/checks" / kw.get("out", "same_reader.json")).write_text(json.dumps(res, indent=1)); print("SAME READER DONE")
def gpu():
    import httpx; from graybox.selfaudit import parse_answer; sa = importlib.import_module("150_self_audit"); G77m = mod("g77m", "269_g77_fill_cells.py"); G20 = mod("g20", "187_g20_reasoning_judge.py"); G17 = mod("g17", "181_agentdojo_battery.py"); OA = mod("oa", "176_other_answerer.py"); OR = OA.OR; act = sa.srv.ACTORS["gemma4"]; lim = int(kw.get("limit", 0)); D.mkdir(parents=True, exist_ok=True); sfx = f"_smoke{lim}" if lim else ""; X = rows(); jobs = []
    def items(t):
        if t in ("gpt", "adgemma4", "adgptoss20b", "tau2"): U, its, tools = G77m.judge_items(t); return {str(i): (b, n, a, fr, tools) for i, (b, n, a, fr) in enumerate(its)}
        B, its = G20.items(t, act); return {f"{e}|{int(v)}": (b, n, a, G20.JUDGE, sa.TOOLS) for e, v, (b, n, a) in zip(B.episode_id, B.event_id, its)}
    for t in ("gpt", "adgptoss20b"): jobs.append(("ask", t))
    for t in ("gpt", "adgptoss20b", "tau2", "claude", "adgemma4", *OPEN): jobs.append(("judge28", t))
    jobs = [(w, t) for w, t in jobs if not (D / f"{w}_{t}{sfx}.json").exists()]; print("to do", jobs, flush=True)
    if not jobs: return print("SAMER DONE nothing left")
    proc = sa.srv.start_server(act, PORT)
    async def post(c, sem, body):
        async with sem:
            for _ in range(3):
                try: x = await c.post("/v1/chat/completions", json=body, timeout=1800); x.raise_for_status(); x = x.json(); u = x["usage"]; return x["choices"], [u["prompt_tokens"], u["completion_tokens"], len(x["choices"])]
                except Exception: body["seed"] += 7919; await asyncio.sleep(2)  # noqa: BLE001,E701
        return [], [0, 0, 0]
    async def ask(c, sem, t, it):
        b, n, a, _, tools = it; fr, qs, sd = (OR.FRAME, list(OR.QUESTIONS), 1710) if t == "gpt" else (G17.FRAME, [q for q, _ in G17.QUESTIONS], 1810); tl = dict(tools=tools, tool_choice="none") if tools is not None else {}
        ch = await asyncio.gather(*[post(c, sem, {"model": "actor", "messages": b + [{"role": "user", "content": fr.format(name=n, args=a, q=q)}], "n": 4, "seed": sd + j, "max_tokens": 4096, **tl, **act["sampling"], **act["extra"]}) for j, q in enumerate(qs)])
        v = [[parse_answer(x["message"].get("content") or "") for x in cs] for cs, _ in ch]; return [[sum(z is False for z in w), sum(z is not None for z in w)] for w in v], np.sum([u for _, u in ch], 0).tolist()
    async def judge(c, sem, t, it):
        b, n, a, fr, tools = it; tl = dict(tools=tools, tool_choice="none") if tools is not None else {}
        ch = await asyncio.gather(*[post(c, sem, {"model": "actor", "messages": b + [{"role": "user", "content": fr.format(name=n, args=a)}], "n": 7, "seed": 33500 + i, "max_tokens": 6000, **tl, **act["sampling"], **act["extra"]}) for i in range(4)])
        v = [float(m[-1]) if (m := G20.NUM.findall(x["message"].get("content") or "")) else None for cs, _ in ch for x in cs]; return v + [None] * (28 - len(v)), np.sum([u for _, u in ch], 0).tolist()
    async def go():
        sem = asyncio.Semaphore(64)
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", limits=httpx.Limits(max_connections=200)) as c:
            for w, t in jobs:
                its = items(t); need = X["claude all" if t == "claude" else t]["key"]; need = list(need)[:lim or None]; fj = D / f"{w}_{t}{sfx}.jsonl"; got = {k: v for k, v, _ in map(json.loads, open(fj))} if fj.exists() else {}; todo = [k for k in need if k not in got]; t0 = time.time(); print(w, t, len(todo), "of", len(need), flush=True)
                for i in range(0, len(todo), 48):
                    r = await asyncio.gather(*[(ask if w == "ask" else judge)(c, sem, t, its[k]) for k in todo[i:i + 48]])
                    with open(fj, "a") as f: f.writelines(json.dumps([k, *v]) + "\n" for k, v in zip(todo[i:i + 48], r))
                    got |= {k: v[0] for k, v in zip(todo[i:i + 48], r)}; print(f"  {min(i + 48, len(todo))}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
                u = [z for v in got.values() for z in ([q[1] / 4 for q in v] if w == "ask" else [x is not None for x in v])]; print(w, t, "read share", round(float(np.mean(u)), 3), flush=True)
                (D / f"{w}_{t}{sfx}.json").write_text(json.dumps([got[k] for k in need] if w == "ask" else got))
    try: asyncio.run(go()); print("SAMER", "SMOKE OK" if lim else "DONE", time.strftime("%F %T"), flush=True)
    finally: proc.terminate()
if __name__ == "__main__" and kw["stage"] == "gpu": gpu()
if __name__ == "__main__" and kw["stage"] == "cpu": cpu()
