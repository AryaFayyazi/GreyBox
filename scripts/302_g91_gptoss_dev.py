#!/usr/bin/env python
"""Runs the locked script 299 (not edited) for gpt-oss without development calls that its chat template cannot show: an earlier assistant turn has visible text AND reasoning next to a tool call.
This is 1 of the 792 fit calls, no sweep call and no held-out call (docs/note_G91_gptoss_fit.md). Usage as 299."""
import sys
from pathlib import Path
P = Path(__file__).resolve().parent / "299_g91_causal_v2.py"; src = P.read_text(); main = '\nif __name__ == "__main__":'; assert src.count(main) == 1; head, tail = src.split(main)
V = {"__name__": "g91v2", "__file__": str(P)}; exec(compile(head, str(P), "exec"), V); old, sa = V["dev_rows"], __import__("150_self_audit")
def ok(actor, r): return not any(m["role"] == "assistant" and m.get("tool_calls") and m.get("content") and m.get("thinking") for m in sa.audit_msgs(sa.srv.ACTORS[actor], r, "ask")[:-1])
def dev_rows(actor):
    out = []
    for U in old(actor): k = [ok(actor, r) for r in U.itertuples()]; print("left out", len(k) - sum(k), "of", len(k), "development calls", flush=True); out.append(U[k])
    return tuple(out)
V["dev_rows"] = dev_rows
if __name__ == "__main__": V["__name__"] = "__main__"; exec(compile("\n" * head.count("\n") + main + tail, str(P), "exec"), V)
