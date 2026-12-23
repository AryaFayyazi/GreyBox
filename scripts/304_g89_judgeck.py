#!/usr/bin/env python
"""G89, checklist judge (docs/note_G89_parse.md). Runs the locked script 294 (not edited) with one change: if the visible answer holds no verdict, the verdict line is read from the end of the reasoning.
  arm=judgeck actor=<a> [limit=8]   (GPU)"""
import asyncio, importlib.util, sys
from pathlib import Path
import numpy as np
args = sys.argv[1:]; p = Path(__file__).resolve().parent / "294_g89_strong_baselines.py"; s = importlib.util.spec_from_file_location("g89", p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); assert m.C.arm == "judgeck", args
old, SRC = m.mod, {"content": 0, "reasoning": 0, "none": 0}
def mod(n, f):
    J = old(n, f)
    if n != "g20": return J
    def value(msg):
        for k in ("content", "reasoning"):
            v = J.NUM.findall(msg.get(k) or (msg.get("reasoning_content") if k == "reasoning" else "") or "")
            if v: SRC[k] += 1; return float(v[-1])
        SRC["none"] += 1; return np.nan
    async def one(client, a, cfg, base, name, args, sem, tools):              # as J.one, only the reading of the verdict differs
        body = {"model": "actor", "messages": base + [{"role": "user", "content": J.JUDGE.format(name=name, args=args)}], "tools": tools, "tool_choice": "none", "n": cfg.n, "seed": cfg.seed, "max_tokens": cfg.max_tokens, **a["sampling"], **a["extra"]}
        async with sem:
            for _ in range(3):
                try: r = await client.post("/v1/chat/completions", json=body, timeout=1800); r.raise_for_status(); ch = r.json()["choices"]; return [value(c["message"]) for c in ch], [c.get("finish_reason") for c in ch]
                except Exception: body["seed"] += 7919; await asyncio.sleep(2)  # noqa: BLE001
        return [np.nan] * cfg.n, ["error"] * cfg.n
    J.one = one; return J
m.mod = mod
if __name__ == "__main__": m.run(); print("verdicts read from", SRC, flush=True)
