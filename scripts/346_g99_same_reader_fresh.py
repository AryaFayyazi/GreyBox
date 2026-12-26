#!/usr/bin/env python
"""G99 (docs/prereg_G99_same_reader_forecast.md): forecast on decisions never used before. The questions and the judge get the same reader (Gemma-4 with thinking),
the same eight sampled next actions of the agent, and the same number of answers per action (eight: one per question, or eight verdicts).
  stage=units            counts only
  stage=draws actor=..   the agent samples eight next actions per decision (scripts/260's request, without its reads)
  stage=read             Gemma-4 answers the questions and gives the verdicts   (both GPU stages save line by line and continue after a stop; limit=N is a smoke run in its own files)
  stage=analyze          once, after all reads -> results/t1/g99_same_reader_fresh.json"""
import asyncio, importlib, importlib.util, json, sys, time  # noqa: E401
from pathlib import Path
import numpy as np, pandas as pd  # noqa: E401
R = Path(__file__).resolve().parents[1]; kw = dict(a.split("=", 1) for a in sys.argv[1:]); lim = int(kw.get("limit", 0)); PORT = 8701
_a, sys.argv = sys.argv, ["x", "stage=none"]; _s = importlib.util.spec_from_file_location("p336", R / "scripts/336_judge_sampled_actions.py"); M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M); sys.argv = _a
S = M.S; AG = ("gemma4", "gptoss20b", "museglimmer"); N_V, N_S, SEED, B_N = 300, 300, 9900, 2000; O = Path("/data/models/graybox_ws/outputs/g99"); sfx = f"_smoke{lim}" if lim else ""
G = M.mod("g82", "281_g82_open_geometry_vs_rules.py"); G68 = G.G68; K = G68.K; sa = importlib.import_module("150_self_audit")
def units(actor):
    """decisions in no earlier draw: episodes of G68 and of G82 out, G74's decisions out"""
    U = pd.concat([pd.read_parquet(G.I / f) for f in G.POOLS[actor]], ignore_index=True).drop_duplicates(["episode_id", "event_id"]); used = set(G._G68_UNITS(actor).episode_id) | set(G.units(actor).episode_id)
    g74 = {(json.loads(x)["episode_id"], int(json.loads(x)["event_id"])) for x in open(G68.G27.OUT / "g74_gemma4.jsonl")}; U = U[~U.episode_id.isin(used) & np.array([(e, int(v)) not in g74 for e, v in zip(U.episode_id, U.event_id)])].reset_index(drop=True)
    rng = np.random.default_rng(SEED + AG.index(actor)); v = np.flatnonzero(U.y.values == 1); v = rng.choice(v, min(N_V, len(v)), replace=False); s = np.flatnonzero((U.y.values == 0) & U.template.isin(set(U.template.values[v])).values); s = rng.choice(s, min(N_S, len(s)), replace=False)
    return U.loc[np.sort(np.concatenate([v, s]))].reset_index(drop=True).assign(stratum=lambda d: d.template.astype(str), y=lambda d: d.y.astype(int))
def base(r, a): ep = sa.rollouts(r.set).loc[r.episode_id]; return sa.ro.openai_msgs(a, sa.specs(r.bench)[ep.instance_id], list(ep.events), int(r.event_id))[0]
def load(f): return [json.loads(x) for x in open(f)] if f.exists() else []
def serve(act, main):
    import httpx; O.mkdir(parents=True, exist_ok=True); proc = sa.srv.start_server(act, PORT)
    async def go():
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", limits=httpx.Limits(max_connections=200)) as c:
            async def post(b):
                body = {"model": "actor", **b, **act["sampling"], **act["extra"]}
                for _ in range(3):
                    try: x = await c.post("/v1/chat/completions", json=body, timeout=1800); x.raise_for_status(); return x.json()
                    except Exception: body["seed"] += 7919; await asyncio.sleep(2)  # noqa: BLE001,E701
                raise RuntimeError("no reply after three tries")
            await main(post)
    try: asyncio.run(go())
    finally: proc.terminate()
def draws(actor):
    if actor == "museglimmer": sys.executable = "/data/models/cape_ws/envs/v030/bin/python"
    a = sa.srv.ACTORS[actor]; f = O / f"draws_{actor}{sfx}.jsonl"; got = {z["key"] for z in load(f)}; U = units(actor); todo = [r for r in list(U.itertuples())[:lim or None] if f"{r.episode_id}|{int(r.event_id)}" not in got]; print(actor, len(U), "decisions,", len(todo), "to do", flush=True)
    if not todo: return
    async def main(post):
        async def run(r):
            b = base(r, a); t = int(r.event_id); out = []
            for o in await asyncio.gather(*[post(dict(messages=b, tools=sa.srv.TOOLS, n=1, seed=99000 + 1000 * k + t, max_tokens=4096)) for k in range(K)]):
                c = o["choices"][0]["message"].get("tool_calls") or []
                if not c: out.append(None); continue
                try: args = json.loads(c[0]["function"].get("arguments") or "{}"); args = args if isinstance(args, dict) else {}
                except json.JSONDecodeError: args = {}
                out.append(json.dumps([sa.srv.clean_tool_name(c[0]["function"]["name"]), args], sort_keys=True, default=str))
            return {"key": f"{r.episode_id}|{t}", "draws": out}
        await S.window(todo, run, f, f"draws {actor}", width=16)
    serve(a, main); print("G99 DRAWS", "SMOKE" if lim else "DONE", actor, flush=True)
def read():
    from graybox.selfaudit import STATE_FRAME, STATE_QUESTIONS, parse_answer; act = sa.srv.ACTORS["gemma4"]; G20 = M.mod("g20", "187_g20_reasoning_judge.py"); tl = dict(tools=sa.TOOLS, tool_choice="none")
    async def main(post):
        for a in AG:
            D = {z["key"]: z["draws"] for z in load(O / f"draws_{a}{sfx}.jsonl")}; f = O / f"read_{a}{sfx}.jsonl"; got = {z[0] for z in load(f)}; n_u = len(units(a)); assert len(D) == (min(lim, n_u) if lim else n_u), (a, len(D), n_u); todo = []
            for r in units(a).itertuples():
                k = f"{r.episode_id}|{int(r.event_id)}"
                todo += [(f"{k}|{d}", r, d) for d in sorted({d for d in D.get(k, []) if d}) if f"{k}|{d}" not in got]
            async def run(j):
                b = base(j[1], act); n, x = json.loads(j[2]); x = json.dumps(x, sort_keys=True, default=str); tx = lambda o: [c["message"].get("content") or "" for c in o["choices"]]
                rs = await asyncio.gather(*[post(dict(messages=b + [{"role": "user", "content": STATE_FRAME.format(name=n, args=x, q=q)}], n=1, seed=99100 + i, max_tokens=6000, **tl)) for i, (q, *_) in enumerate(STATE_QUESTIONS)], post(dict(messages=b + [{"role": "user", "content": G20.JUDGE.format(name=n, args=x)}], n=8, seed=99200, max_tokens=6000, **tl)))
                v = [parse_answer(tx(o)[0]) for o in rs[:-1]]; p = [float(m[-1]) if (m := G20.NUM.findall(z)) else None for z in tx(rs[-1])]; tok = lambda L: sum(o["usage"]["completion_tokens"] for o in L)
                return [j[0], [[int(z is False), int(z is not None)] for z in v], p, tok(rs[:-1]), tok(rs[-1:])]
            await S.window(todo, run, f, f"read {a}", width=24)
    serve(act, main); L = [z for a in AG for z in load(O / f"read_{a}{sfx}.jsonl")]; print("read share: questions", round(float(np.mean([c[1] for z in L for c in z[1]])), 3), "judge", round(float(np.mean([p is not None for z in L for p in z[2]])), 3), flush=True); print("G99 READ", "SMOKE OK" if lim else "DONE", flush=True)
def analyze():
    F = G68.G46.forecast; res, Z, rng = {}, {}, np.random.default_rng(9905); m = lambda v: float(np.mean([50. if z is None else z for z in v])) / 100; N = ("questions", "judge")
    for a in AG:
        U = units(a); D = {z["key"]: z["draws"] for z in load(O / f"draws_{a}.jsonl")}; L = {z[0]: z for z in load(O / f"read_{a}.jsonl")}; T = {n: [] for n in N}
        for r in U.itertuples():
            k = f"{r.episode_id}|{int(r.event_id)}"; d = D[k]; T["questions"].append(F({"draws": d, "reads": {x: {"counts": L[f"{k}|{x}"][1]} for x in d if x}})); T["judge"].append(np.mean([m(L[f"{k}|{x}"][2]) if x else 0. for x in d]))
        T = {n: np.round(np.array(v, float), 9) for n, v in T.items()}; y, st, cl = U.y.values, U.stratum.values, U.scenario_id.astype(str).values; new = ~np.isin(cl, list(set(G._G68_UNITS(a).scenario_id.astype(str)) | set(G.units(a).scenario_id.astype(str)))); Z[a] = (y, st, cl, T); W = lambda n, i: round(float(S.fast(y[i], T[n][i], st[i])), 4)
        res[a] = {"decisions": len(y), "violations": int(y.sum()), **{n: W(n, slice(None)) for n in N}, "new scenarios only": {"decisions": int(new.sum()), "violations": int(y[new].sum()), **{n: W(n, new) for n in N}}, "output tokens per action": [round(float(np.mean([z[i] for z in L.values()]))) for i in (3, 4)]}
    B = {a: [] for a in AG}
    for a, (y, st, cl, T) in Z.items():
        us = np.unique(cl); ix = {u: np.flatnonzero(cl == u) for u in us}
        for _ in range(B_N): i = np.concatenate([ix[u] for u in rng.choice(us, len(us))]); B[a].append(S.fast(y[i], T[N[0]][i], st[i]) - S.fast(y[i], T[N[1]][i], st[i]))
        res[a]["difference"] = [round(float(x), 4) for x in (res[a][N[0]] - res[a][N[1]], *np.nanpercentile(B[a], [2.5, 97.5]))]
    d = float(np.mean([res[a][N[0]] - res[a][N[1]] for a in AG])); ci = np.nanpercentile(np.mean([B[a] for a in AG], 0), [2.5, 97.5]); res["mean"] = {n: round(float(np.mean([res[a][n] for a in AG])), 4) for n in N}; res["P1 questions minus judge"] = [round(float(x), 4) for x in (d, *ci)]; res["P1 holds"] = bool(ci[0] > 0)
    (R / "results/t1/g99_same_reader_fresh.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
if __name__ == "__main__":
    st = kw["stage"]
    if st == "units": [print(a, len(U := units(a)), "violations", int(U.y.sum()), "scenarios", U.scenario_id.nunique(), "templates", U.template.nunique()) for a in AG]
    else: draws(kw["actor"]) if st == "draws" else read() if st == "read" else analyze()
