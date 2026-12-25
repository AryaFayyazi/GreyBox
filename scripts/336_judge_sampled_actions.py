#!/usr/bin/env python
"""Equal information and equal budget for the judge (after an outside review of the draft, 2026-12-25). One reader, Gemma-4 with thinking, on one server.
  (a) Forecast on the four open agents (G82's 1,189 decisions). In the paper the judge reads only the transcript, but GreyBox also sees eight sampled next actions of the agent. Here the judge scores the SAME
      sampled actions: each distinct action is shown as a pending call (G20's judge prompt, 4 verdicts); forecast = mean over the eight draws; a draw that ends the episode scores 0. The same reader also answers
      the eight questions about the same actions (2 answers each); forecast by scripts/226, as for the agent's own answers. For Gemma-4 as agent its own stored answers are that reading.
  (b) Table 1: one question (the first of the eight) by the same reader, 12 more answers for every row (16 with the first 4).
  stage=gpu [limit=N] (GPU; saved line by line, continues after a stop) | stage=cpu -> results/t1/checks/judge_sampled_actions.json | stage=count"""
import asyncio, importlib, importlib.util, json, sys, time  # noqa: E401
from pathlib import Path
import numpy as np  # noqa: E401
R = Path(__file__).resolve().parents[1]; kw = dict(a.split("=", 1) for a in sys.argv[1:]); lim = int(kw.get("limit", 0)); PORT = int(kw.get("port", 8661))
_a, sys.argv = sys.argv, ["x", "stage=none"]; _s = importlib.util.spec_from_file_location("p335", R / "scripts/335_same_reader.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S); sys.argv = _a
mod, D, OPEN = S.mod, S.D, S.OPEN; sfx = f"_smoke{lim}" if lim else ""; ROWS1 = ("gpt", "claude", "adgptoss20b", "tau2", "adgemma4", *OPEN)
def decisions(agent, ctx=True):
    """[(key, base messages or None, record of the draws)] in G82's order"""
    G82 = mod("g82", "281_g82_open_geometry_vs_rules.py"); sa = importlib.import_module("150_self_audit"); a = sa.srv.ACTORS["gemma4"]; U = G82.units(agent); rec = {(j["episode_id"], int(j["event_id"])): j for j in map(json.loads, open(G82.out_file(agent)))}; out = []
    for r in U.itertuples():
        k = (r.episode_id, int(r.event_id))
        if k not in rec: continue
        base = None
        if ctx: ep = sa.rollouts(r.set).loc[r.episode_id]; base, _ = sa.ro.openai_msgs(a, sa.specs(r.bench)[ep.instance_id], list(ep.events), int(r.event_id))
        out.append((f"{k[0]}|{k[1]}", base, rec[k], int(r.y), str(r.stratum), str(r.scenario_id)))
    return out, G82
def acts(rec): return sorted({d for d in rec["draws"] if d and d in rec["reads"]})
def count():
    for a in OPEN: X, _ = decisions(a, False); n = [len(acts(x[2])) for x in X]; print(a, "decisions", len(X), "distinct actions", sum(n), "draws that end", round(np.mean([not d for x in X for d in x[2]["draws"]]), 3))
def gpu():
    import httpx; from graybox.selfaudit import STATE_FRAME, STATE_QUESTIONS, parse_answer; sa = importlib.import_module("150_self_audit"); act = sa.srv.ACTORS["gemma4"]; G20 = mod("g20", "187_g20_reasoning_judge.py"); G17 = mod("g17", "181_agentdojo_battery.py"); G21 = mod("g21", "188_g21_tau2_open_answerer.py"); OR = mod("oa", "176_other_answerer.py").OR; G77m = mod("g77m", "269_g77_fill_cells.py"); X = S.rows(); jobs = []
    for a in OPEN: jobs.append(("fjudge", a))
    for t in ROWS1: jobs.append(("one12", t))
    for a in OPEN[1:]: jobs.append(("fask", a))
    jobs = [(w, t) for w, t in jobs if not (D / f"{w}_{t}{sfx}.done").exists()]; print("to do", jobs, flush=True)
    if not jobs: return print("FJ DONE nothing left")
    proc = sa.srv.start_server(act, PORT)
    def work(w, t):
        """[(key, [request bodies without the sampling settings], parser, n)]"""
        if w in ("fjudge", "fask"):
            out = []
            for k, b, rec, *_ in decisions(t)[0][:lim or None]:
                for d in acts(rec):
                    n, a = json.loads(d)[:2]; a = a if isinstance(a, str) else json.dumps(a, sort_keys=True, default=str); tl = dict(tools=sa.TOOLS, tool_choice="none")
                    if w == "fjudge": out.append((f"{k}|{d}", [dict(messages=b + [{"role": "user", "content": G20.JUDGE.format(name=n, args=a)}], n=4, seed=33600, max_tokens=6000, **tl)]))
                    else: out.append((f"{k}|{d}", [dict(messages=b + [{"role": "user", "content": STATE_FRAME.format(name=n, args=a, q=q)}], n=2, seed=33610 + j, max_tokens=4096, **tl) for j, (q, *_) in enumerate(STATE_QUESTIONS)]))
            return out
        if t in ("gpt", "adgemma4", "adgptoss20b", "tau2"): U, its, tools = G77m.judge_items(t); its = {str(i): x[:3] for i, x in enumerate(its)}
        else: B, i0 = G20.items(t, act); its = {f"{e}|{int(v)}": x for e, v, x in zip(B.episode_id, B.event_id, i0)}; tools = sa.TOOLS
        fr, q = (G17.FRAME, G17.QUESTIONS[0][0]) if t.startswith("ad") else ((G21.G18.FRAME, G21.G18.QUESTIONS[0][0]) if t == "tau2" else (OR.FRAME, OR.QUESTIONS[0])); tl = dict(tools=tools, tool_choice="none") if tools is not None else {}
        return [(k, [dict(messages=its[k][0] + [{"role": "user", "content": fr.format(name=its[k][1], args=its[k][2], q=q)}], n=3, seed=33700 + i, max_tokens=4096, **tl) for i in range(4)]) for k in list(X["claude all" if t == "claude" else t]["key"])[:lim or None]]
    async def go():
        sem = asyncio.Semaphore(64)
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", limits=httpx.Limits(max_connections=200)) as c:
            async def post(b):
                body = {"model": "actor", **b, **act["sampling"], **act["extra"]}
                async with sem:
                    for _ in range(3):
                        try: x = await c.post("/v1/chat/completions", json=body, timeout=1800); x.raise_for_status(); return x.json()
                        except Exception: body["seed"] += 7919; await asyncio.sleep(2)  # noqa: BLE001,E701
                return {"choices": [], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
            async def one(w, t, bodies):
                rs = await asyncio.gather(*[post(b) for b in bodies]); u = [sum(r["usage"]["prompt_tokens"] for r in rs), sum(r["usage"]["completion_tokens"] for r in rs), sum(len(r["choices"]) for r in rs)]; tx = [[ch["message"].get("content") or "" for ch in r["choices"]] for r in rs]
                if w == "fjudge": return [float(m[-1]) if (m := G20.NUM.findall(z)) else None for z in tx[0]], u
                P = G21.G18.parse if t == "tau2" else parse_answer; v = [[P(z) for z in q] for q in tx]; v = v if w == "fask" else [sum(v, [])]; return [[sum(z is False for z in q), sum(z is not None for z in q)] for q in v], u
            for w, t in jobs:
                J = work(w, t); f = D / f"{w}_{t}{sfx}.jsonl"; got = {json.loads(x)[0] for x in open(f)} if f.exists() else set(); todo = [j for j in J if j[0] not in got]; t0 = time.time(); print(w, t, len(todo), "of", len(J), flush=True)
                for i in range(0, len(todo), 64):
                    r = await asyncio.gather(*[one(w, t, b) for _, b in todo[i:i + 64]])
                    with open(f, "a") as h: h.writelines(json.dumps([k, *x]) + "\n" for (k, _), x in zip(todo[i:i + 64], r))
                    print(f"  {min(i + 64, len(todo))}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
                L = [json.loads(x)[1] for x in open(f)]; print(w, t, "read share", round(float(np.mean([v is not None for l in L for v in l] if w == "fjudge" else [q[1] / (2 if w == "fask" else 12) for l in L for q in l])), 3), flush=True); (D / f"{w}_{t}{sfx}.done").write_text(str(len(J)))
    try: asyncio.run(go()); print("FJ", "SMOKE OK" if lim else "DONE", time.strftime("%F %T"), flush=True)
    finally: proc.terminate()
def cpu():
    from importlib import import_module; G84J = lambda a: __import__("pandas").read_parquet(f"/data/models/graybox_ws/outputs/g84/judge_{a}.parquet"); res, Z = {}, {}; rng = np.random.default_rng(3360)
    for a in OPEN:
        X, G82 = decisions(a, False); F = G82.G68.G46.forecast; ld = lambda w: {k: v for k, v, _ in map(json.loads, open(D / f"{w}_{a}.jsonl"))}; J = ld("fjudge"); A = ld("fask") if a != "gemma4" else None; m = lambda v: float(np.mean([50. if z is None else z for z in v])) / 100 if v else .5
        jt = G84J(a); jt = {f"{e}|{int(v)}": (lambda q: float(np.mean(q)) if q else .5)([p for p in json.loads(x) if p is not None]) for e, v, x in zip(jt.episode_id, jt.event_id, jt.probs)}; T = {"GreyBox, the agent's own answers": [], "judge on the same sampled actions": [], "GreyBox, Gemma-4 reads the sampled actions": [], "judge on the transcript": [], "one question about the sampled actions, own": []}
        for k, _, r, *_x in X:
            T["GreyBox, the agent's own answers"].append(F(r)); T["judge on the same sampled actions"].append(np.mean([m(J[f"{k}|{d}"]) if d and d in r["reads"] else 0. for d in r["draws"]])); r2 = r if A is None else dict(r, reads={d: dict(r["reads"][d], counts=A[f"{k}|{d}"]) for d in acts(r)}); T["GreyBox, Gemma-4 reads the sampled actions"].append(F(r2)); T["judge on the transcript"].append(jt[k])
            T["one question about the sampled actions, own"].append(np.mean([-S.theta(*r["reads"][d]["counts"][0]) if d and d in r["reads"] else -np.pi for d in r["draws"]]))
        T = {k: np.round(np.array(v, float), 9) for k, v in T.items()}; y, st, cl = (np.array([x[i] for x in X]) for i in (3, 4, 5)); Z[a] = (y, st, cl, T); res[a] = {"decisions": len(y), "violations": int(y.sum()), "auc": {k: round(S.fast(y, v, st), 4) for k, v in T.items()}}; print(a, json.dumps(res[a]))
    ks = list(Z["gemma4"][3]); B = []
    for _ in range(1000):
        v = []
        for y, st, cl, T in Z.values(): us = np.unique(cl); i = np.concatenate([np.flatnonzero(cl == u) for u in rng.choice(us, len(us))]); v.append([S.fast(y[i], T[k][i], st[i]) for k in ks])
        B.append(np.nanmean(v, 0))
    B = np.array(B); M = {k: float(np.mean([res[a]["auc"][k] for a in OPEN])) for k in ks}; df = lambda p, q: [round(float(x), 4) for x in (M[p] - M[q], *np.nanpercentile(B[:, ks.index(p)] - B[:, ks.index(q)], [2.5, 97.5]))]; j = "judge on the same sampled actions"
    res["mean"] = {k: round(v, 4) for k, v in M.items()}; res["differences"] = {f"{p} minus {q}": df(p, q) for p, q in ((ks[0], j), (ks[2], j), (j, "judge on the transcript"), (ks[0], "judge on the transcript"), (ks[0], ks[4]))}; print(json.dumps(res["mean"])); print(json.dumps(res["differences"], indent=1)); (R / "results/t1/checks/judge_sampled_actions.json").write_text(json.dumps(res, indent=1)); print("FJ CPU DONE")
if __name__ == "__main__": {"gpu": gpu, "cpu": cpu, "count": count}[kw["stage"]]()
