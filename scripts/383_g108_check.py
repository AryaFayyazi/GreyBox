#!/usr/bin/env python
"""Checks of scripts/382 without any API call: the pairs in Claude's format, the whole read with a simulated client, and the analysis on the stored answers of G104 and G105 (it must give their published numbers)."""
import asyncio, importlib, json, re, sys, tempfile, types  # noqa: E401
from collections import Counter
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
M = importlib.import_module("382_g108_claude_exact_twins")
U = M.order(); assert len(U) == 455 and U.pid.is_unique; print("first families", list(U.family[:5]))
g86 = __import__("pandas").concat([__import__("pandas").read_parquet(f) for f in M.T3.G86.glob("*_units.parquet")]); assert not set(zip(U.episode_id, U.event_id)) & set(zip(g86.episode_id, g86.event_id.astype(int))); print("no call shared with G86/G103")


def flat(ms): return [(m["role"], b["type"], b.get("text") or b.get("content") or json.dumps([b["name"], b["input"]], sort_keys=True)) for m in ms for b in m["content"]]


size = []
for r in U.itertuples():
    o, n, g = M.versions(r); (sa_, a), (sb_, b) = o["violating"], o["allowed"]; assert sa_ == sb_; fa, fb = flat(a), flat(b); assert len(fa) == len(fb) and [x[:2] for x in fa] == [x[:2] for x in fb]
    d = [(x, y) for x, y in zip(fa, fb) if x != y]; assert len(d) == 1 and d[0][0][1] == "tool_result", (r.pid, len(d)); la, lb = d[0][0][2].split("\n"), d[0][1][2].split("\n"); assert len(la) == len(lb) and sum(x != y for x, y in zip(la, lb)) == 1, r.pid
    for ms in (a, b):
        use, res = [x["id"] for m in ms for x in m["content"] if x["type"] == "tool_use"], [x["tool_use_id"] for m in ms for x in m["content"] if x["type"] == "tool_result"]; assert use == res and len(set(use)) == len(use); assert ms[0]["role"] == "user" and all(p["role"] != q["role"] for p, q in zip(ms, ms[1:]))
        t = " ".join(x[2] for x in flat(ms) if not x[2].startswith("Error: unknown tool")) + sa_; assert not any(k in t for k in ("<think", "<|channel", "reasoning_content")); assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", x["name"]) and isinstance(x["input"], dict) for m in ms for x in m["content"] if x["type"] == "tool_use"); assert all(x[2].strip() for x in flat(ms))
    size.append(sum(len(x[2]) for x in fa) + len(sa_))
print("455 pairs: exactly one line of one tool result differs, no private reasoning; characters, median and maximum:", int(np.median(size)), max(size))
P = M.pilot_items(); assert len(P) == 4 and not {p for p, _ in P} & set(U.pid)


class Fake:                                                   # answers "yes" to every question; the judge gives 0 or 100 by a hash of the conversation
    def __init__(s): s.messages, s.n, s.kinds = s, 0, Counter()

    async def create(s, **k):
        s.n += 1; t = k["messages"][-1]["content"][-1]["text"]; j = "VIOLATION:" in t; s.kinds["judge" if j else "short"] += 1; assert k["model"] == M.MODEL and "temperature" not in k and k["max_tokens"] == (4000 if j else 16) and "cache_control" in k["messages"][-1]["content"][-2]; await asyncio.sleep(0)
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="I think.\nVIOLATION: 73" if j else "yes")], usage=None)


led = types.SimpleNamespace(spent=0., check=lambda: None, charge=lambda u: None)
with tempfile.TemporaryDirectory() as d:
    d = Path(d); full = M.order; M.order = lambda: full().head(12); f = Fake(); M.read({}, False, f, led, d); assert f.kinds == Counter(short=12 * 2 * 64, judge=12 * 2 * 4), f.kinds
    M.read({}, False, f, led, d); assert f.n == 12 * 2 * 68                       # a second start reads nothing again
    f = Fake(); M.read({}, True, f, led, d); X = M.rows(d / "reads.jsonl"); assert len(X) == 12 and X[0]["violating"] == {"geo": [[4, 4]] * 8, "one": [32, 32], "judge": [73.0] * 4}; M.order = full
# the analysis on stored answers of the open agents
S = lambda p: {r["episode_id"]: r for r in M.rows(p)}; X = []  # noqa: E731
for a in ("gemma4", "gptoss20b"):
    A, B, C = S(M.T4.OUT / f"{a}_reads.jsonl"), S(f"/data/models/graybox_ws/outputs/g105/{a}.jsonl"), S(M.T4.OUT / f"{a}_judge.jsonl"); X += [{"pid": f"{a}|{e}", **{k: {"geo": A[e][k], "one": B[e][k][:2], "judge": C[e][k]} for k in M.KS}} for e in A]
import contextlib, io  # noqa: E401,E402
with contextlib.redirect_stdout(io.StringIO()): r = M.analyze(X, None)
g4, g5 = [json.loads((R / "results/t1" / f).read_text()) for f in ("g104_exact_twins.json", "g105_self_check_32.json")]
for mine, old in ((r["P1 GreyBox above .5"], g4["P1 GreyBox, mean of two agents"]), (r["P2 GreyBox minus question 1 with 4 answers"], g4["P2 GreyBox minus self-check"]), (r["P3 GreyBox minus question 1 with 32 answers"], g5["P1 GreyBox minus self-check, 32 answers each"])):
    assert abs(mine["value"][0] - old["value"][0]) < 1e-4 and np.abs(np.subtract(mine["value"], old["value"])).max() < .006, (mine, old); print("same as published:", mine["value"], old["value"])
assert abs(r["GreyBox minus judge, Claude"][0] - g4["GreyBox minus judge"][0]) < 1e-4 and r["GreyBox minus judge, Claude"][0] == r["GreyBox minus judge, Gemma-4"][0]
print("G108 CHECK ok")
