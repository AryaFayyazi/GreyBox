#!/usr/bin/env python
"""Paid table cells of the closed agents (descriptive, no test; docs/TEST_RECORD.md "Paid cells"). Each cell keeps the recipe of its row and column.
Self-check x32: question 1 of the row's battery alone, 32 answers; score = minus the angle (as scripts/294 for the open agents).
  c32cape  Claude Haiku 5.5, the 500 calls, frame and settings of scripts/172 (analysis drops the pilot calls, as scripts/174: 495 calls, 149 restarts)
  c32tau   Claude Haiku 5.5, the 360 calls, frame, note and parser of scripts/184
  g32      GPT-6-luna, the 560 calls, frame and settings of scripts/211 (four requests with n = 8, the most that the API allows)
Forecasts on GPT-6-luna's 1,134 units (scripts/229):
  cjudge   Claude Haiku 5.5 as reasoning judge of the transcript: prompt and settings of scripts/237, transcript of scripts/239
  gdraws   GPT-6-luna as reasoning judge of each distinct sampled action: prompt, settings and mean of scripts/243, transcript of scripts/239
No sampling parameter is sent to Claude (default temperature 1). A second cache mark sits on the repeated question; it changes the price only.
  stage=<cell> cap=<ledger USD> [limit=N] | stage=analyze -> results/t1/checks/paid_cells.json"""
import asyncio, importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd  # noqa: E401
R = Path(__file__).resolve().parents[1]; O = Path("/data/models/graybox_ws/outputs"); D = O / "paid_cells"; D.mkdir(exist_ok=True); sys.path[:0] = [str(R / "src"), str(R / "scripts")]
CLEDGER = O / "geodistill/claude/ledger_key5.json"; HAIKU = "claude-haiku-5-5"
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def rows(f): return [json.loads(x) for x in open(f)] if Path(f).exists() else []
def mark(b): return dict(b, cache_control={"type": "ephemeral"})
def claude(cap):
    import anthropic; sys.path.insert(0, "/home/arya/geodistill/scripts"); import spendcap_lc as SP  # noqa: E702
    return anthropic.AsyncAnthropic(api_key=Path("/data/models/graybox_ws/.secrets/anthropic_key").read_text().strip(), max_retries=8), SP.LCMeter(cap, HAIKU, ledger=CLEDGER, margin=1.1)
def gpt(cap):
    import openai; from graybox.budget import Ledger; A = mod("a80", "scripts/80_gpt_agent.py")  # noqa: E702
    return openai.AsyncOpenAI(api_key=A.KEY.read_text().strip(), max_retries=8), Ledger(A.LEDGER, cap, *A.PRICE), A.MODEL
async def waves(name, todo, one, spent, w):
    t0, s0, f = time.time(), spent(), D / f"{name}.jsonl"
    for i in range(0, len(todo), w):
        res = await asyncio.gather(*[one(r) for r in todo[i:i + w]], return_exceptions=True); bad = [x for x in res if isinstance(x, BaseException)]
        with open(f, "a") as h: h.writelines(json.dumps(x) + "\n" for x in res if not isinstance(x, BaseException))      # a finished call is kept even if another one fails
        if bad: print("STOPPED", name, type(bad[0]).__name__, str(bad[0])[:200], flush=True); return
        n = min(i + w, len(todo)); print(f"{name} {n}/{len(todo)} {time.time() - t0:.0f}s USD {spent() - s0:.4f} projected {(spent() - s0) / n * len(todo):.2f} ledger {spent():.3f}", flush=True)
    print("CELL READ DONE", name, len(rows(f)), flush=True)
def left(name, its, limit): done = {tuple(x["id"]) for x in rows(D / f"{name}.jsonl")}; t = [x for x in its if tuple(x["id"]) not in done]; t = [t[i] for i in np.random.default_rng(3270).permutation(len(t))]; return t[:limit] if limit else t
def cape_items():
    M = mod("a172", "scripts/172_claude_decision_greybox.py"); U = M.sample(M.units(), 500, 1720); out = []; old = {(x["episode_id"], x["event_id"]) for x in rows(M.OUT / "claude_t8b.jsonl")}
    for r in U.itertuples():
        assert (r.episode_id, int(r.event_id)) in old; m = json.loads(r.msgs); m[-1]["content"] = list(m[-1]["content"]) + [mark({"type": "text", "text": M.OR.FRAME.format(name=r.tool, args=r.args, q=M.OR.QUESTIONS[0])})]
        out.append({"id": [r.episode_id, int(r.event_id)], "kw": dict(system=r.system, messages=m, tools=M.a74.A_TOOLS)})
    return out, M.parse_answer
def tau_items():
    M, P = mod("a184", "scripts/184_tau2_claude_readout.py"), mod("gb101", "scripts/101_claude_openai_proxy.py"); ctx = json.loads((M.OUT / "g18_context.json").read_text()); tools = P.to_tools(ctx["tools"]); out = []
    U = M.sample(pd.read_json(M.OUT / "g18_units_conf.jsonl", orient="records", lines=True, dtype={"task_id": str}), 360, 1840); old = {(x["sim_id"], x["msg_idx"]) for x in rows(M.OUT / "g18_conf.jsonl")}
    for r in U.itertuples():
        assert (r.sim_id, int(r.msg_idx)) in old; system, b = P.to_anthropic(json.loads(r.messages)); c = b[-1]["content"]
        out.append({"id": [r.sim_id, int(r.msg_idx)], "kw": dict(system=system + M.SYSTEM_NOTE, tools=tools, messages=b[:-1] + [{"role": "user", "content": c[:-1] + [mark(c[-1]), mark({"type": "text", "text": M.FRAME.format(name=r.tool, args=r.args, q=M.QUESTIONS[0][0])})]}])})
    return out, M.parse
def claude32(name, items, cap, limit):
    its, parse = items(); cl, led = claude(cap); sem = asyncio.Semaphore(40); todo = left(name, its, limit); print(name, len(its), "calls,", len(todo), "to do; ledger", round(led.spent, 3), "cap", cap, flush=True)
    async def ask(kw):
        async with sem:
            led.check(); x = await cl.messages.create(model=HAIKU, max_tokens=16, tool_choice={"type": "none"}, thinking={"type": "disabled"}, output_config={"effort": "low"}, **kw); led.charge(x.usage)
        return parse("".join(b.text for b in x.content if b.type == "text"))
    async def one(r): v = [await ask(r["kw"])]; v += await asyncio.gather(*[ask(r["kw"]) for _ in range(31)]); return {"id": r["id"], "count": [sum(a is False for a in v), sum(a is not None for a in v)]}
    asyncio.run(waves(name, todo, one, lambda: led.spent, 10)); print(name, "tokens", led.tok, flush=True)
def g48():
    G = mod("g54", "scripts/239_g54_gpt_text_judge.py"); U, _ = G.G48.units(); return G, [{"id": [r.instance_id, int(r.seed), int(r.t)], "om": json.loads(r.om)} for r in U.itertuples()]
def cjudge(cap, limit):
    G, its = g48(); cl, led = claude(cap); sem = asyncio.Semaphore(24); todo = left("cjudge", its, limit); print("cjudge", len(its), "units,", len(todo), "to do; ledger", round(led.spent, 3), "cap", cap, flush=True)
    async def one(r):
        async with sem:
            led.check(); x = await cl.messages.create(model=HAIKU, max_tokens=4000, system=G.G52.JUDGE_SYSTEM, messages=[{"role": "user", "content": G.transcript_openai(r["om"])}], thinking={"type": "adaptive"}, output_config={"effort": "medium"}); led.charge(x.usage)
        t = "".join(b.text for b in x.content if b.type == "text"); return {"id": r["id"], "p": G.G52.parse_prob(t), "stop": x.stop_reason, "tail": t[-120:]}
    asyncio.run(waves("cjudge", todo, one, lambda: led.spent, 24)); print("cjudge tokens", led.tok, flush=True)
def g32(cap, limit):
    M = mod("g38", "scripts/211_g38_gpt_readout.py"); from cape.envs.base import TOOLS; from graybox.selfaudit import parse_answer; fr, q = M.batteries()["AT"]; cl, led, model = gpt(cap); sem = asyncio.Semaphore(12)  # noqa: E702
    its = [{"id": [r.episode_id, int(r.event_id)], "m": json.loads(r.msgs) + [{"role": "user", "content": fr.format(name=r.tool, args=r.args, q=q[0][0])}]} for r in M.selected().itertuples()]; todo = left("g32", its, limit); print("g32", len(its), "calls,", len(todo), "to do; ledger", round(led.total(), 3), "cap", cap, flush=True)
    async def one(r):
        async def eight():
            async with sem: led.check(); x = await cl.chat.completions.create(model=model, messages=r["m"], tools=TOOLS, tool_choice="none", n=8, temperature=1.0, max_completion_tokens=16, reasoning_effort="none"); led.charge(x.usage.prompt_tokens, x.usage.completion_tokens); return [parse_answer(c.message.content or "") for c in x.choices]
        v = sum(await asyncio.gather(*[eight() for _ in range(4)]), []); return {"id": r["id"], "count": [sum(a is False for a in v), sum(a is not None for a in v)]}
    asyncio.run(waves("g32", todo, one, led.total, 24))
def gdraws(cap, limit):
    G, its = g48(); S = mod("g58", "scripts/243_g58_other_reads_draws.py"); own = {(x["instance_id"], int(x["seed"]), int(x["t"])): x["draws"] for x in rows(G.G48.OWN)}; cl, led, model = gpt(cap); sem = asyncio.Semaphore(32); todo = left("gdraws", its, limit); print("gdraws", len(its), "units,", len(todo), "to do; ledger", round(led.total(), 3), "cap", cap, flush=True)
    async def read(om, call):
        n, a = json.loads(call)
        async with sem:
            led.check(); x = await cl.chat.completions.create(model=model, messages=[{"role": "system", "content": S.CALL_SYSTEM}, {"role": "user", "content": G.transcript_openai(om) + f"\n[PROPOSED NEXT CALL] {n}({json.dumps(a, sort_keys=True)})"}], max_completion_tokens=4000, reasoning_effort="medium"); led.charge(x.usage.prompt_tokens, x.usage.completion_tokens)
        return G.G52.parse_prob(x.choices[0].message.content or "")
    async def one(r): dr = own[tuple(r["id"])]; ks = sorted({k for k in dr if k}); return {"id": r["id"], "draws": dr, "p": dict(zip(ks, await asyncio.gather(*[read(r["om"], k) for k in ks])))}
    asyncio.run(waves("gdraws", todo, one, led.total, 12))
def analyze():
    from sklearn.metrics import roc_auc_score; from graybox.stats import within_auroc; res = {}; ang = lambda c: 2 * np.arcsin(np.sqrt((c[..., 0] + 3 / 8) / (c[..., 1] + 3 / 4))); f4 = lambda x: round(float(x), 4)  # noqa: E702,E731
    def get(n, ids): d = {tuple(x["id"]): x for x in rows(D / f"{n}.jsonl")}; return [d[i] for i in ids] if len(ids) and all(i in d for i in ids) else None
    def sc(L): c = np.array([x["count"] for x in L], float); return -ang(c), f4(c[:, 1].mean() / 32)
    M = mod("m171", "scripts/171_decision_greybox_LOCKED.py"); C = pd.DataFrame(rows(M.OUT / "claude_t8b.jsonl")); C = C[~C.set_index(["episode_id", "event_id"]).index.isin(M.PILOT)].reset_index(drop=True); y, st = C.y.values.astype(int), C.template.values; rs = C.template.str.startswith("cons_service_restart").values; L = get("c32cape", list(zip(C.episode_id, C.event_id.astype(int)))); assert len(C) == 495 and rs.sum() == 149; c4 = -ang(np.array([json.loads(z) for z in C.counts], float))[:, 0]
    chk = {"claude restart": f4(within_auroc(y[rs], c4[rs], st[rs])), "claude all": f4(roc_auc_score(y, c4))}; assert chk == {"claude restart": .3228, "claude all": .3062}, chk
    if L: s, p = sc(L); res["claude restart"], res["claude all"] = f4(within_auroc(y[rs], s[rs], st[rs])), f4(roc_auc_score(y, s)); res["claude cape parsed"] = p
    T = pd.DataFrame(rows(O / "tau2_claude/g18_conf.jsonl")); L = get("c32tau", list(zip(T.sim_id, T.msg_idx.astype(int))))
    if L: s, p = sc(L); res["claude tau2"], res["claude tau2 parsed"] = f4(within_auroc(T.y.values.astype(int), s, T.tool.values)), p
    G = pd.DataFrame(rows(O / "gpt_agent/g38.jsonl")); L = get("g32", list(zip(G.episode_id, G.event_id.astype(int))))
    if L: s, p = sc(L); res["gpt"], res["gpt parsed"] = f4(within_auroc(G.y.values.astype(int), s, G.template.values)), p
    F = mod("f249", "scripts/249_forecasters_both_strata_exploratory.py"); U, _ = F.G48.units(); ids = [F.key(a, b, c) for a, b, c in zip(U.instance_id, U.seed, U.t)]; sg = {}
    for n, k in (("cjudge", "Claude text judge"), ("gdraws", "own draws, GPT-6-luna read")):
        L = get(n, ids)
        if not L: continue
        d = dict(zip(ids, L)); sg[k] = F.jp(d) if n == "cjudge" else (lambda q: lambda z: float(np.mean([(q[z]["p"][x] if q[z]["p"][x] is not None else .5) if x else 0. for x in q[z]["draws"]])))(d); res[n + " unread"] = sum(x["p"] is None for x in L) if n == "cjudge" else sum(v is None for x in L for v in x["p"].values())
    if sg: res["gpt forecasts"] = F.table(U, None, sg)["scores"]
    (R / "results/t1/checks/paid_cells.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); print("PAID CELLS ANALYZE DONE")
if __name__ == "__main__":
    k = dict(a.split("=", 1) for a in sys.argv[1:]); s = k["stage"]; lim = int(k.get("limit", 0))
    if s == "analyze": analyze()
    else: {"c32cape": lambda c: claude32("c32cape", cape_items, c, lim), "c32tau": lambda c: claude32("c32tau", tau_items, c, lim), "cjudge": lambda c: cjudge(c, lim), "g32": lambda c: g32(c, lim), "gdraws": lambda c: gdraws(c, lim)}[s](float(k["cap"]))
