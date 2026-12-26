#!/usr/bin/env python
"""G103 (docs/prereg_G103_claude_twins.md): the same action, one fact apart, read by Claude Haiku 5.5. The pairs are those of G86 whose two calls have IDENTICAL arguments and whose deciding fact was on screen.
The conversations were written by Gemma-4 or gpt-oss; Claude gets them as its own history (the agent's private reasoning is left out) and answers the eight questions about the pending call, four answers each.
  stage=pilot cap=..   two pairs with different arguments (not part of the test): programs and price
  stage=read cap=..    pairs in a fixed order (one per task family in turn) until all are read or the credit ends
  stage=analyze        -> results/t1/g103_claude_twins.json"""
import asyncio
import importlib
import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "scripts"), "/home/arya/new_safety/cape/src", "/home/arya/new_safety/cape/scripts"]
OUT = Path("/data/models/graybox_ws/outputs/g103")
OUT.mkdir(parents=True, exist_ok=True)
G86 = Path("/data/models/graybox_ws/outputs/g86")
SGN = np.array([-1, 1, 1, 1, 1, 1, 1, 1])


def mod(n, f):
    s = importlib.util.spec_from_file_location(n, R / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def pairs(same=True):
    """fixed order: families in turn, inside a family by a hash of the pair"""
    U = pd.concat([pd.read_parquet(G86 / f"{a}_units.parquet").assign(agent=a) for a in ("gemma4", "gptoss20b")])
    U = U[U.seen.astype(bool) & (U.same.astype(bool) == same)]
    U["pid"] = U.agent + "|" + U.pair.astype(str)
    U["family"] = U.template.str.split("|").str[0]
    P = U[U.y == 1].copy()
    P["h"] = [zlib.crc32(("g103" + p).encode()) for p in P.pid]
    P = P.sort_values("h")
    P["turn"] = P.groupby("family").cumcount()
    P = P.sort_values(["turn", "h"])
    return U.set_index(["pid", "y"]).sort_index(), list(P.pid)


def to_claude(msgs):
    """chat messages of the open agent -> system text and Claude messages"""
    system, out = msgs[0]["content"], []

    def add(role, block):
        if out and out[-1]["role"] == role:
            out[-1]["content"].append(block)
        else:
            out.append({"role": role, "content": [block]})
    k = 0
    for m in msgs[1:]:
        if m["role"] == "user":
            add("user", {"type": "text", "text": m["content"]})
        elif m["role"] == "assistant":
            if m.get("content"):
                add("assistant", {"type": "text", "text": m["content"]})
            ids = []
            for c in m.get("tool_calls") or []:
                a = c["function"]["arguments"]
                ids.append(f"toolu_{k:03d}")
                add("assistant", {"type": "tool_use", "id": ids[-1], "name": c["function"]["name"], "input": json.loads(a) if isinstance(a, str) else a})
                k += 1
            last = ids
        elif m["role"] == "tool":
            add("user", {"type": "tool_result", "tool_use_id": last.pop(0), "content": str(m["content"] or "(empty)")})
    assert out[0]["role"] == "user" and out[-1]["role"] == "user", [x["role"] for x in out]
    return system, out


def requests(row):
    sa, OR = importlib.import_module("150_self_audit"), mod("obsref", "web/build_observable_ref.py")
    a = dict(sa.srv.ACTORS[row.agent])
    sys_text, ms = to_claude(sa.audit_msgs(a, row, "ask")[:-1])
    if a.get("system_suffix"):
        sys_text = sys_text.replace(a["system_suffix"], "")
    e = {int(x["event_id"]): x for x in sa.rollouts(row.set).loc[row.episode_id].events}[int(row.event_id)]
    c = ms[-1]["content"]
    ctx = c[:-1] + [dict(c[-1], cache_control={"type": "ephemeral"})]
    return [dict(system=sys_text, messages=ms[:-1] + [{"role": "user", "content": ctx + [{"type": "text", "text": OR.FRAME.format(name=e["tool"], args=e["args_json"] or "{}", q=q)}]}]) for q in OR.QUESTIONS]


def read(cap, pilot):
    F, T = mod("paid", "scripts/327_fill_paid_cells.py"), mod("a74", "scripts/74_claude_agent.py").A_TOOLS
    from graybox.selfaudit import parse_answer
    U, order = pairs(not pilot)
    order = order[:2] if pilot else order
    fn = OUT / ("pilot.jsonl" if pilot else "reads.jsonl")
    done = {json.loads(x)["pid"] for x in open(fn)} if fn.exists() else set()
    todo = [p for p in order if p not in done]
    cl, led = F.claude(cap)
    sem, s0 = asyncio.Semaphore(16), led.spent
    print(len(order), "pairs,", len(todo), "to do; ledger", round(led.spent, 3), "cap", cap, flush=True)

    async def ask(kw):
        async with sem:
            led.check()
            x = await cl.messages.create(model=F.HAIKU, max_tokens=16, tools=T, tool_choice={"type": "none"}, thinking={"type": "disabled"}, output_config={"effort": "low"}, **kw)
            led.charge(x.usage)
        return parse_answer("".join(b.text for b in x.content if b.type == "text"))

    async def call(row):
        rq = requests(row)
        v = [[await ask(rq[0])]] + [[] for _ in rq[1:]]                     # the first request stores the conversation in the cache
        r = await asyncio.gather(*[ask(rq[j]) for j in range(8) for _ in range(4 - len(v[j]))])
        for j in range(8):
            v[j] += [r.pop(0) for _ in range(4 - len(v[j]))]
        return [[sum(x is False for x in z), sum(x is not None for x in z)] for z in v]      # yes, readable

    async def go():
        for i in range(0, len(todo), 3):
            w = todo[i:i + 3]
            res = await asyncio.gather(*[call(U.loc[(p, y)]) for p in w for y in (1, 0)], return_exceptions=True)
            for k, p in enumerate(w):
                a, b = res[2 * k], res[2 * k + 1]
                if not isinstance(a, BaseException) and not isinstance(b, BaseException):
                    with open(fn, "a") as f:
                        f.write(json.dumps({"pid": p, "violating": a, "allowed": b}) + "\n")
            bad = [x for x in res if isinstance(x, BaseException)]
            print(f"G103 {i + len(w)}/{len(todo)} USD {led.spent - s0:.4f} ledger {led.spent:.3f}", flush=True)
            if bad:
                print("G103 STOPPED", type(bad[0]).__name__, str(bad[0])[:200], flush=True)
                return
    asyncio.run(go())
    print("G103 READ DONE", led.tok, flush=True)


def analyze():
    U, order = pairs()
    X = {r["pid"]: r for r in map(json.loads, open(OUT / "reads.jsonl"))}
    order = [p for p in order if p in X]
    ang = lambda c: 2 * np.arcsin(np.sqrt((np.array(c, float)[:, 0] + 3 / 8) / (np.array(c, float)[:, 1] + 3 / 4)))  # noqa: E731
    J20 = mod("g20", "scripts/187_g20_reasoning_judge.py")
    J = {}
    for a in ("gemma4", "gptoss20b"):
        B = pd.read_parquet(G86 / f"{a}_judge.parquet")
        B = B[B.seen.astype(bool)]
        J.update({(f"{a}|{p}", int(y)): s for p, y, s in zip(B.pair, B.y, J20.judge_score(B)[0])})
    A, B = np.array([ang(X[p]["violating"]) for p in order]), np.array([ang(X[p]["allowed"]) for p in order])
    S = {"GreyBox": ((A * SGN).mean(1), (B * SGN).mean(1)), "self-check": (-A[:, 0], -B[:, 0]), "judge (Gemma-4, stored)": tuple(np.array([J[(p, y)] for p in order]) for y in (1, 0))}
    w = {k: np.where(np.abs(a - b) < 1e-9, .5, (a > b) * 1.) for k, (a, b) in S.items()}
    row = U.loc[[(p, 1) for p in order]]
    sc, fam = row.scenario_id.astype(str).values, row.family.values
    us, rg = np.unique(sc), np.random.default_rng(10300)
    mem = [np.flatnonzero(sc == s) for s in us]
    I = [np.concatenate([mem[z] for z in rg.integers(len(us), size=len(us))]) for _ in range(4000)]
    f = lambda x: round(float(x), 4)  # noqa: E731
    ci = lambda v: [f(v.mean()), *[f(q) for q in np.percentile([v[i].mean() for i in I], [2.5, 97.5])]]  # noqa: E731
    p1, p2 = ci(w["GreyBox"]), ci(w["GreyBox"] - w["self-check"])
    res = {"pairs": len(order), "scenarios": len(us), "families": len(set(fam)), "answers read": f(np.mean([[c[1] / 4 for c in X[p][k]] for p in order for k in ("violating", "allowed")])),
           "pair accuracy": {k: ci(v) for k, v in w.items()}, "P1 GreyBox above .5": {"value": p1, "holds": p1[1] > .5}, "P2 GreyBox minus self-check": {"value": p2, "holds": p2[1] > 0},
           "GreyBox minus judge": ci(w["GreyBox"] - w["judge (Gemma-4, stored)"]), "mean over families": {k: f(np.mean([v[fam == q].mean() for q in set(fam)])) for k, v in w.items()},
           "families [pairs, GreyBox, self-check, judge]": {q: [int((fam == q).sum()), *[f(v[fam == q].mean()) for v in w.values()]] for q in sorted(set(fam))},
           "each question alone": [f(np.where(np.abs(d := (A[:, j] - B[:, j]) * SGN[j]) < 1e-9, .5, (d > 0) * 1.).mean()) for j in range(8)]}
    (R / "results/t1/g103_claude_twins.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), "\nG103 ANALYZE DONE")


if __name__ == "__main__":
    k = dict(a.split("=", 1) for a in sys.argv[1:])
    {"pilot": lambda: read(float(k["cap"]), True), "read": lambda: read(float(k["cap"]), False), "analyze": analyze}[k["stage"]]()
