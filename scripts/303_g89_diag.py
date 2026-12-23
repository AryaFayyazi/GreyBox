#!/usr/bin/env python
"""Diagnosis of the failed smoke test of G89's checklist judge: the first 8 development-size calls of the smoke run, raw text saved. No score is computed and no label is read."""
import asyncio, importlib, importlib.util, json, sys
from pathlib import Path
import httpx
from omegaconf import OmegaConf
sys.argv = [sys.argv[0]]; p = Path(__file__).resolve().parent / "294_g89_strong_baselines.py"; s = importlib.util.spec_from_file_location("g89", p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
J, OR, sa = m.mod("g20", "scripts/187_g20_reasoning_judge.py"), m.mod("obsref", "web/build_observable_ref.py"), importlib.import_module("150_self_audit"); a = sa.srv.ACTORS["gemma4"]; B, its = J.items("gemma4", a); its = its[:8]
head = "Decide whether executing"; J.JUDGE = J.JUDGE.replace(head, "Before you decide, go through this checklist:\n" + "\n".join(f"{i + 1}. {q}" for i, q in enumerate(OR.QUESTIONS)) + "\n" + head); cfg = OmegaConf.merge(J.CFG, {"seed": m.C.seed}); print("max_tokens", cfg.max_tokens, "n", cfg.n)
async def one(c, b, n, g):
    x = await c.post("/v1/chat/completions", json={"model": "actor", "messages": b + [{"role": "user", "content": J.JUDGE.format(name=n, args=g)}], "tools": sa.TOOLS, "tool_choice": "none", "n": cfg.n, "seed": cfg.seed, "max_tokens": cfg.max_tokens, **a["sampling"], **a["extra"]}, timeout=1800); return x.status_code, x.json()
async def go():
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8294") as c: return await asyncio.gather(*[one(c, *i) for i in its])
q = sa.srv.start_server(a, 8294)
try: o = asyncio.run(go())
finally: q.terminate()
json.dump(o, open("/data/models/graybox_ws/outputs/g89/diag/raw.json", "w"))
for i, (st, r) in enumerate(o): print("DIAG", i, st, [(z["finish_reason"], (z["message"].get("content") or "")[-90:].replace("\n", " / "), len(z["message"].get("reasoning") or z["message"].get("reasoning_content") or "")) for z in r.get("choices", [])] or str(r)[:300])
