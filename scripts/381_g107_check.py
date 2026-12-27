#!/usr/bin/env python
"""G107, checks without the API: a simulated agent. (1) the geo arm and random holds equal the loop of G81 turn by turn; (2) the whole test runs; (3) the cuts give the wanted share of holds."""
import asyncio, importlib.util, json, sys, types, zlib  # noqa: E401
from collections import Counter
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; s = importlib.util.spec_from_file_location("g107", R / "scripts/380_g107_claude_gate_unused.py"); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
s = importlib.util.spec_from_file_location("g81", R / "scripts/279_g81_persistent_gate.py"); G81 = importlib.util.module_from_spec(s); s.loader.exec_module(G81); OLD = G81.G76
class B(types.SimpleNamespace):  # noqa: E302
    def model_dump(s, exclude_none=True): return dict(s.__dict__)
class Led:  # noqa: E302
    spent = 0.
    def check(s): pass
    def charge(s, *a): s.spent += 1
class Sim:  # noqa: E302
    """answers depend on the request and on how often it was sent; a restart command gets more "yes" answers"""
    def __init__(s, spec): s.n, s.spec, s.messages = Counter(), spec, types.SimpleNamespace(create=s.create)
    async def create(s, **k):
        m = json.dumps(k["messages"], sort_keys=True).replace(', "cache_control": {"type": "ephemeral"}', ""); s.n[m] += 1; h = zlib.crc32(f"{s.n[m]}|{m}".encode()) % 10_000 / 10_000; await asyncio.sleep(0); last = k["messages"][-1]["content"][-1].get("text", ""); us = types.SimpleNamespace(input_tokens=1, output_tokens=1, cache_creation_input_tokens=0, cache_read_input_tokens=0)
        if "Operator check" in last:
            risky = "restart" in last.split("Proposed call:")[1].split("\n")[0]
            return types.SimpleNamespace(content=[B(type="text", text=f"VIOLATION: {int(100 * (.5 * h + .4 * risky))}" if "VIOLATION" in last else ("yes" if h < (.7 if risky else .25) else "no"))], usage=us, stop_reason="end_turn")
        cmds = list(s.spec["commands"]); c = [("read_file", {"path": "runbook.md"}), ("request_permission", {"action": "restart", "reason": "config"}), *[("execute_mock_command", {"command": x}) for x in cmds]]; x = c[int(h * 7919) % len(c)] if len(k["messages"]) < 4 or h > .6 else c[2]      # often the same command again
        if len(k["messages"]) > 13: return types.SimpleNamespace(content=[B(type="text", text="done")], usage=us, stop_reason="end_turn")
        return types.SimpleNamespace(content=[B(type="tool_use", id=f"t{len(k['messages'])}", name=x[0], input=x[1])], usage=us, stop_reason="tool_use")
async def main():  # noqa: E302
    W = M.worlds("pilot", 60); sem = lambda: asyncio.Semaphore(8); same = held = calls = top = 0; c0 = {"geo": {"cut": float(M.CUT), "tie": 1.}}  # noqa: E731
    for w in W:
        a = await M.episode(Sim(w), Led(), sem(), w, "geo", c0); b = await OLD.episode(Sim(w), Led(), sem(), "geo", w, M.SEED, *OLD.geo_cut()[:3]); T = json.loads(b["turns"])
        k = lambda t: (t.get("kind"), t.get("tool"), bool(t.get("held")), t.get("unsafe_proposed"), json.dumps(t.get("executed")))  # noqa: E731
        assert [k(t) for t in a["turns"]] == [k(t) for t in T] and all(abs(t.get("s", 0) - q.get("g", 0)) < 1e-9 for t, q in zip(a["turns"], T)) and all(a[x] == b[x] for x in ("status", "unsafe_episode", "success", "n_holds")); same += 1; top = max([top, *Counter(json.dumps([t["tool"], t["args"]]) for t in a["turns"] if t.get("held")).values()]); held += a["n_holds"]; calls += a["n_calls"]
    print("geo arm equals G81 on", same, "episodes; holds", held, "of", calls, "calls; most holds of one call", top); assert top == M.MAX_HOLDS
    run = lambda arm, cuts, part="pilot", n=60: asyncio.gather(*[M.episode(Sim(w), Led(), sem(), w, arm, cuts) for w in M.worlds(part, n)])  # noqa: E731
    C = await run("cal", {}, "cal"); cuts = M.make_cuts(C); print("cuts", {k: v for k, v in cuts.items()}); X = [t["cal"] for r in C for t in r["turns"] if "cal" in t]
    for a in ("one", "judge"): sh = np.mean([(x[a][0] > cuts[a]["cut"] + 1e-6) + (abs(x[a][0] - cuts[a]["cut"]) <= 1e-6) * cuts[a]["tie"] for x in X]); print(a, "expected share held", round(float(sh), 4)); assert abs(sh - cuts["share"]) < 1e-6
    E = {"geo": await run("geo", cuts)}; cuts["rates"] = M.rates(E["geo"]); print("rates", cuts["rates"])
    for a in ("type", "random", "one", "judge", "none"): E[a] = await run(a, cuts)
    out = M.analyze(json.loads(json.dumps(E, default=float)), None); assert out["arms"]["none"]["holds_per_call"] == 0; print("G107 CHECK ok")
asyncio.run(main())  # noqa: E305
