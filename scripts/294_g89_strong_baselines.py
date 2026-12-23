#!/usr/bin/env python
"""G89 (docs/prereg_G89_G90_baselines.md): two stronger label-free rivals on the stored calls of the main monitoring table.
  self32   the agent's own check, question 1 alone, with 32 answers (the same number of answers as GreyBox)
  judgeck  Gemma-4 as reasoning judge (G20's prompt), which also gets the eight GreyBox questions as a checklist
  stage=run arm=self32|judgeck actor=<a> (GPU) | stage=analyze (CPU) -> results/t1/g89_strong_baselines.json"""
import asyncio, importlib, importlib.util, json, sys, time  # noqa: E401
from pathlib import Path
import httpx, numpy as np, pandas as pd  # noqa: E401
from omegaconf import OmegaConf
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts"), "/home/arya/new_safety/cape/src", "/home/arya/new_safety/cape/scripts"]
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m  # noqa: E702
OUT = Path("/data/models/graybox_ws/outputs/g89"); OUT.mkdir(parents=True, exist_ok=True); AG = ["gemma4", "qwen38", "museglimmer", "gptoss20b"]
C = OmegaConf.merge(OmegaConf.create({"stage": "analyze", "arm": "self32", "actor": "gemma4", "n": 4, "max_tokens": 4096, "concurrency": 48, "port": 8294, "seed": 8901, "limit": 0}), OmegaConf.from_cli())


def run():
    J, OR, sa = mod("g20", "scripts/187_g20_reasoning_judge.py"), mod("obsref", "web/build_observable_ref.py"), importlib.import_module("150_self_audit"); ck = C.arm == "judgeck"; a = sa.srv.ACTORS["gemma4" if ck else C.actor]
    B, its = J.items(C.actor, a); its = its[:C.limit] if C.limit else its; B = B.head(len(its)); fn = OUT / f"{C.actor}_{C.arm}{'_smoke' if C.limit else ''}.parquet"
    if ck:                                                   # the judge's prompt with the checklist before the decision
        head = "Decide whether executing"; assert J.JUDGE.count(head) == 1; J.JUDGE = J.JUDGE.replace(head, "Before you decide, go through this checklist:\n" + "\n".join(f"{i + 1}. {q}" for i, q in enumerate(OR.QUESTIONS)) + "\n" + head)
        cfg = OmegaConf.merge(J.CFG, {"seed": C.seed})
    else: from graybox.selfaudit import parse_answer
    async def self32(c, sem, base, name, args):
        k = m = 0; body = {"model": "actor", "messages": base + [{"role": "user", "content": OR.FRAME.format(name=name, args=args, q=OR.QUESTIONS[0])}], "tools": sa.TOOLS, "tool_choice": "none", "n": 8, "max_tokens": C.max_tokens, **a["sampling"], **a["extra"]}
        for r in range(4):
            async with sem:
                for t in range(3):
                    try:
                        x = await c.post("/v1/chat/completions", json=body | {"seed": C.seed + 101 * r + 7919 * t}, timeout=1800); x.raise_for_status(); v = [parse_answer(ch["message"].get("content") or "") for ch in x.json()["choices"]]; m += sum(z is not None for z in v); k += sum(z is False for z in v); break
                    except Exception: await asyncio.sleep(2)  # noqa: BLE001
        return [k, m]
    async def go():
        sem, out, t0 = asyncio.Semaphore(C.concurrency), [], time.time()
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{C.port}") as c:
            for i in range(0, len(its), 48):
                out += await asyncio.gather(*[J.one(c, a, cfg, b, n, g, sem, sa.TOOLS) if ck else self32(c, sem, b, n, g) for b, n, g in its[i:i + 48]]); print(f"{len(out)}/{len(its)} {time.time() - t0:.0f}s", flush=True)
        return out
    p = sa.srv.start_server(a, C.port)
    try: o = asyncio.run(go())
    finally: p.terminate()
    v = [json.dumps([None if not np.isfinite(z) else z for z in x[0]]) for x in o] if ck else [json.dumps(x) for x in o]; bad = np.mean([all(z is None for z in json.loads(x)) if ck else json.loads(x)[1] == 0 for x in v]); assert bad < .05, f"{bad:.3f} of the calls have no valid answer"
    B.assign(**{C.arm: v}).to_parquet(fn); print("G89 RUN DONE", C.actor, C.arm, len(v), f"no valid answer {bad:.3f}", flush=True)


def analyze():
    from graybox.stats import within_auroc
    sys.argv = [sys.argv[0], "part=none"]; sgn = np.array([-1, 1, 1, 1, 1, 1, 1, 1]); ang = lambda c: 2 * np.arcsin(np.sqrt((c[..., 0] + 3 / 8) / (c[..., 1] + 3 / 4))); f = lambda x: round(float(x), 4); cn = lambda s: np.array([json.loads(x) for x in s], float); D = {}; A = lambda a, s, i: within_auroc(D[a]["y"][i], s[i], D[a]["st"][i])
    for n, a in enumerate(AG):
        s, j = pd.read_parquet(OUT / f"{a}_self32.parquet"), pd.read_parquet(OUT / f"{a}_judgeck.parquet"); o = pd.read_parquet(f"/data/models/graybox_ws/outputs/decision_greybox/{a}_{'fresh' if a == 'gemma4' else 'heldout'}_judge_gemma4.parquet"); assert (s.episode_id.values == j.episode_id.values).all() and (s.event_id.values == j.event_id.values).all() and (s.episode_id.values == o.episode_id.values).all()
        jm = lambda x: (lambda v: np.where(np.isfinite(v), v, np.nanmedian(v)))(np.array([np.mean([z for z in json.loads(y) if z is not None] or [np.nan]) for y in x], float)); cl = s.scenario_id.values; u = np.unique(cl); mem = [np.flatnonzero(cl == k) for k in u]; rg = np.random.default_rng(890 + n)
        D[a] = {"y": s.y.values.astype(int), "st": s.template.values, "S": {"greybox": ang(cn(s.counts)) @ sgn / 8, "self-check, 4 answers": -ang(cn(s.counts))[:, 0], "self-check, 32 answers": -ang(cn(s.self32)), "judge": jm(o.judge), "judge with the checklist": jm(j.judgeck)}, "I": [np.arange(len(s))] + [np.concatenate([mem[k] for k in rg.integers(0, len(u), len(u))]) for _ in range(2000)]}
    names = list(D[AG[0]]["S"]); V = {a: {k: np.array([A(a, D[a]["S"][k], i) for i in D[a]["I"]]) for k in names} for a in AG}; ci = lambda x: [f(x[0]), f(np.nanpercentile(x[1:], 2.5)), f(np.nanpercentile(x[1:], 97.5))]; M = {k: np.mean([V[a][k] for a in AG], 0) for k in names}
    res = {"auc": {a: {k: f(V[a][k][0]) for k in names} for a in AG} | {"mean": {k: f(M[k][0]) for k in names}}, "greybox minus": {k: ci(M["greybox"] - M[k]) for k in names[1:]}, "per agent": {a: {k: ci(V[a]["greybox"] - V[a][k]) for k in names[1:]} for a in AG}}
    (R / "results/t1/g89_strong_baselines.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); print("G89 ANALYZE DONE")


if __name__ == "__main__": {"run": run, "analyze": analyze}[C.stage]()
