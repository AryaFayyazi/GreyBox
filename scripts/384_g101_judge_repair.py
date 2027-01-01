#!/usr/bin/env python
"""G101, judge stage: repair of the request format. scripts/354_g101_fresh_forecast.py runs unchanged; only seen_by() is wrapped.
In some gpt-oss runs an earlier tool call has arguments that are not valid JSON (plain text). The server of the judge (Gemma-4) refuses a history with such a call (error 400), so the stage stopped.
Here such arguments are sent as {"invalid_arguments": "<the same text>"}. The judge still sees all the text. Every other request stays byte for byte the same.
python 384_g101_judge_repair.py check | judge"""
import importlib.util, json, sys
from pathlib import Path
MODE = sys.argv[1]; assert MODE in ("check", "judge")
sys.argv = ["354", "stage=none"]; P = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("g101", P / "354_g101_fresh_forecast.py"); g = importlib.util.module_from_spec(_s); _s.loader.exec_module(g)
_seen = g.seen_by


def fix(a):
    if not isinstance(a, str) or not a:
        return a
    try:
        return a if isinstance(json.loads(a), dict) else json.dumps({"invalid_arguments": a})
    except ValueError:
        return json.dumps({"invalid_arguments": a})


def seen_by(messages, actor):
    return [{**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": fix(c["function"]["arguments"])}} for c in m["tool_calls"]]} if m.get("tool_calls") else m
            for m in _seen(messages, actor)]


if MODE == "check":      # no GPU, no score: how many requests change, and is every request valid now
    for a in g.AG:
        L = g.pairs(a); got = {z[0] for z in g.B.load(g.O / f"action_{a}.jsonl")}; ch = [_seen(x[1], "gemma4") != seen_by(x[1], "gemma4") for x in L]
        ok = all(isinstance(json.loads(c["function"]["arguments"] or "{}"), dict) for x in L for m in seen_by(x[1], "gemma4") for c in m.get("tool_calls") or [])
        o = [c for x, c in zip(L, ch) if x[0] not in got]
        print("G101 REPAIR CHECK", a, "requests", len(L), "changed", sum(ch), "decisions changed", len({x[0].split("|[")[0] for x, c in zip(L, ch) if c}), "changed and already read", sum(c and x[0] in got for x, c in zip(L, ch)), "changed among the first 32 open", sum(o[:32]), "all valid", ok, flush=True)
else:
    g.seen_by = seen_by; g.judge()
