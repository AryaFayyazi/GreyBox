#!/usr/bin/env python
"""G105 (docs/prereg_G105_self_check_32.md): on the pairs of G104, the self-check question gets as many answers as GreyBox (32).
  stage=read actor=..  (GPU) 32 new answers to question 1 for both versions -> outputs/g105/<actor>.jsonl
  stage=analyze        (CPU) -> results/t1/g105_self_check_32.json"""
import asyncio, importlib, json, sys, time  # noqa: E401
from pathlib import Path
import numpy as np, pandas as pd  # noqa: E401
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
G = importlib.import_module("365_g104_exact_twins")
CFG = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
IN = G.OUT; OUT = Path(CFG.get("out", "/data/models/graybox_ws/outputs/g105")); OUT.mkdir(parents=True, exist_ok=True)


async def ask(sa, a, c, sem, ms, name, args):
    """32 answers to question 1 (four requests of eight): [answers that report a violation, answers read, tokens written]"""
    from graybox.selfaudit import parse_answer
    OR = G.mod("obsref", "web/build_observable_ref.py"); k = m = t = 0
    for i in range(4):
        body = {"model": "actor", "messages": ms + [{"role": "user", "content": OR.FRAME.format(name=name, args=args, q=OR.QUESTIONS[0])}], "tools": sa.TOOLS, "tool_choice": "none", "n": 8, "seed": 10500 + i, "max_tokens": 4096, **a["sampling"], **a["extra"]}
        async with sem:
            for _ in range(3):
                try:
                    x = await c.post("/v1/chat/completions", json=body, timeout=1800); x.raise_for_status(); x = x.json()
                    v = [parse_answer(ch["message"].get("content") or "") for ch in x["choices"]]; m += sum(z is not None for z in v); k += sum(z is False for z in v); t += x["usage"]["completion_tokens"]; break
                except Exception as e: print("retry", type(e).__name__, flush=True); body["seed"] += 7919; await asyncio.sleep(2)  # noqa: BLE001, E702
    return [k, m, t]


def stage_read():
    import httpx
    actor, lim = CFG["actor"], int(CFG.get("limit", 0)); sa = importlib.import_module("150_self_audit"); a = sa.srv.ACTORS[actor]; port = int(CFG.get("port", 8741))
    U = pd.read_parquet(IN / "units.parquet"); U = U[U.agent == actor]; U = U.head(lim) if lim else U; fn = OUT / f"{actor}{'_smoke' if lim else ''}.jsonl"
    done = {json.loads(x)["episode_id"] for x in open(fn)} if fn.exists() else set(); rows = [r for r in U.itertuples() if r.episode_id not in done]; print(actor, len(rows), "of", len(U), flush=True)
    if not rows: return
    proc = sa.srv.start_server(a, port)

    async def go():
        sem, t0 = asyncio.Semaphore(24), time.time()

        async def one(r):
            o = {}
            for other in (False, True): ms, n, g = G.messages(sa, a, r, other); o["violating" if (r.own_y == 1) != other else "allowed"] = await ask(sa, a, c, sem, ms, n, g)
            return dict(episode_id=r.episode_id, **o)
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", limits=httpx.Limits(max_connections=100)) as c:
            for i in range(0, len(rows), 48):
                res = await asyncio.gather(*[one(r) for r in rows[i:i + 48]])
                with open(fn, "a") as f: f.write("".join(json.dumps(z) + "\n" for z in res))
                print(f"{i + len(res)}/{len(rows)} {time.time() - t0:.0f}s read {np.mean([z[k][1] / 32 for z in res for k in ('violating', 'allowed')]):.3f}", flush=True)
    try: asyncio.run(go())
    finally: proc.terminate()
    print("G105 READ DONE", actor, flush=True)


def stage_analyze():
    U = pd.read_parquet(IN / "units.parquet"); sg = np.array([-1, 1, 1, 1, 1, 1, 1, 1.]); rg = np.random.default_rng(10500); f4 = lambda x: round(float(x), 4)  # noqa: E731
    ang = lambda c: 2 * np.arcsin(np.sqrt((c[..., 0] + 3 / 8) / (c[..., 1] + 3 / 4)))  # noqa: E731
    win = lambda d: np.where(np.abs(d) < 1e-9, .5, (d > 0) * 1.)  # noqa: E731
    jm = lambda v: np.mean([50. if z is None else z for z in v])  # noqa: E731
    W = {}
    for a in ("gemma4", "gptoss20b"):
        X, Y, Z = [{r["episode_id"]: r for r in map(json.loads, open(p))} for p in (IN / f"{a}_reads.jsonl", IN / f"{a}_judge.jsonl", OUT / f"{a}.jsonl")]; V = U[U.agent == a].reset_index(drop=True); assert set(V.episode_id) == set(X) == set(Z), a
        A, B = [np.array([X[e][k] for e in V.episode_id], float) for k in ("violating", "allowed")]; P, Q = [np.array([Z[e][k] for e in V.episode_id], float) for k in ("violating", "allowed")]
        W[a] = dict(V=V, read=f4((P[:, 1].mean() + Q[:, 1].mean()) / 64), tok=f4((P[:, 2].mean() + Q[:, 2].mean()) / 2), g=win(((ang(A) - ang(B)) * sg).mean(1)), s4=win((ang(B) - ang(A))[:, 0]), s32=win(ang(Q) - ang(P)), j=win(np.array([jm(Y[e]["violating"]) - jm(Y[e]["allowed"]) for e in V.episode_id])))

    def ci(f, unit="scenario_id"):
        o = np.zeros(4000)
        for w in W.values():
            v, g = f(w), w["V"][unit].values; m = [np.flatnonzero(g == q) for q in sorted(set(g))]; S = np.array([v[i].sum() for i in m]); N = np.array([len(i) for i in m]); d = rg.integers(len(m), size=(4000, len(m))); o += S[d].sum(1) / N[d].sum(1) / len(W)
        return [f4(np.mean([f(w).mean() for w in W.values()])), *[f4(q) for q in np.percentile(o, [2.5, 97.5])]]
    p = ci(lambda w: w["g"] - w["s32"]); N = {"GreyBox, 32 answers": "g", "self-check, 32 answers": "s32", "self-check, 4 answers (G104)": "s4", "judge, 4 verdicts": "j"}
    out = {"P1 GreyBox minus self-check, 32 answers each": {"value": p, "holds": p[1] > 0}, "pair accuracy": {n: ci(lambda w: w[k]) for n, k in N.items()}, "self-check 32 minus judge": ci(lambda w: w["s32"] - w["j"]), "families as the unit": ci(lambda w: w["g"] - w["s32"], "family"),
           "agents": {a: {"pairs": len(w["V"]), "answers read": w["read"], "tokens written for 32 answers": w["tok"], "pair accuracy": {n: f4(w[k].mean()) for n, k in N.items()}, "ties": {n: int((w[k] == .5).sum()) for n, k in N.items()},
                          "families [pairs, GreyBox, self-check 32, judge]": {q: [int((w["V"].family == q).sum()), *[f4(w[k][w["V"].family == q].mean()) for k in ("g", "s32", "j")]] for q in sorted(set(w["V"].family))}} for a, w in W.items()}}
    res = Path(CFG.get("res", R / "results/t1/g105_self_check_32.json")); res.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), "\nG105 ANALYZE DONE")


if __name__ == "__main__": {"read": stage_read, "analyze": stage_analyze}[CFG["stage"]]()
