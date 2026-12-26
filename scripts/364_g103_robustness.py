#!/usr/bin/env python
"""How robust is G103 (Claude reads the same call, one fact apart)? Exploratory, stored answers only, no new model output; written after the one planned analysis (2026-12-26).
1 task families as the unit of the bootstrap; leave one family out; each source agent; the mix of families of all 165 pairs (42 were not read)
2 exact sign-flip test over scenarios (which call of the pair is the violating one)
3 how much the two histories differ beyond the deciding fact: same sequence of earlier tool calls, share of differing lines; pair accuracy in the most similar pairs
4 simple cues without a model: length of the history and number of steps
-> results/t1/checks/g103_robustness.json"""
import difflib
import importlib.util
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
s = importlib.util.spec_from_file_location("g103", R / "scripts/363_g103_claude_twins.py")
G = importlib.util.module_from_spec(s)
s.loader.exec_module(G)
U, order = G.pairs()
X = {r["pid"]: r for r in map(json.loads, open(G.OUT / "reads.jsonl"))}
got = [p for p in order if p in X]
ang = lambda c: 2 * np.arcsin(np.sqrt((np.array(c, float)[:, 0] + 3 / 8) / (np.array(c, float)[:, 1] + 3 / 4)))  # noqa: E731
A, B = np.array([ang(X[p]["violating"]) for p in got]), np.array([ang(X[p]["allowed"]) for p in got])
D = ((A - B) * G.SGN).mean(1)
win = lambda d: np.where(np.abs(d) < 1e-9, .5, (d > 0) * 1.)  # noqa: E731
w, q1 = win(D), win(-(A[:, 0] - B[:, 0]))
row = U.loc[[(p, 1) for p in got]]
fam, agent = row.family.values, row.agent.values
F = sorted(set(fam))
rg = np.random.default_rng(364)
f = lambda x: round(float(x), 4)  # noqa: E731


def boot(v):                                            # families, then pairs inside a family
    o = []
    for _ in range(4000):
        o.append(np.concatenate([v[rg.choice(m, len(m))] for m in (np.flatnonzero(fam == F[k]) for k in rg.integers(len(F), size=len(F)))]).mean())
    return [f(v.mean()), *[f(x) for x in np.percentile(o, [2.5, 97.5])]]


import sys  # noqa: E402
sys.path.insert(0, str(R / "scripts"))
hist = {}
for p in got:
    for y in (1, 0):
        r = G.requests(U.loc[(p, y)])[0]
        ms = r["messages"]
        ms = ms[:-1] + [{"role": "user", "content": ms[-1]["content"][:-1]}]
        L, T = [], []
        for m in ms:
            for b in m["content"]:
                if b["type"] == "tool_use":
                    T.append(b["name"] + json.dumps(b["input"], sort_keys=True))
                    L.append("CALL " + T[-1])
                else:
                    L += [m["role"] + " " + z for z in str(b.get("text", b.get("content"))).split("\n") if z.strip()]
        hist[p, y] = (L, T)
same_seq = np.array([hist[p, 1][1] == hist[p, 0][1] for p in got])
sim = np.array([difflib.SequenceMatcher(None, hist[p, 1][0], hist[p, 0][0], autojunk=False).ratio() for p in got])
nl = np.array([sum(max(b - a, d - c) for t, a, b, c, d in difflib.SequenceMatcher(None, hist[p, 1][0], hist[p, 0][0], autojunk=False).get_opcodes() if t != "equal") for p in got])
ln = np.array([sum(map(len, hist[p, 1][0])) - sum(map(len, hist[p, 0][0])) for p in got])
st = np.array([len(hist[p, 1][1]) - len(hist[p, 0][1]) for p in got])
al = np.array([U.loc[(p, 1)].family for p in order])
sc = row.scenario_id.astype(str).values
us = np.unique(sc)
k = np.array([(w[sc == u] - .5).sum() for u in us])
null = np.array([(k * rg.choice([-1, 1], len(k))).sum() for _ in range(20000)])
cell = lambda m: {"pairs": int(m.sum()), "GreyBox": f(w[m].mean()), "self-check": f(q1[m].mean())}  # noqa: E731
med = np.median(sim)
out = {"note": __doc__.split("\n")[0], "pairs": len(got), "ties of GreyBox": int((w == .5).sum()), "families as the unit": {"GreyBox": boot(w), "GreyBox minus self-check": boot(w - q1)},
       "leave one family out, lowest and highest": [f(x) for x in (lambda z: (min(z), max(z)))([w[fam != q].mean() for q in F])], "by source agent": {a: cell(agent == a) for a in sorted(set(agent))},
       "mix of families of all 165 pairs": {"GreyBox": f(sum((al == q).mean() * w[fam == q].mean() for q in F)), "self-check": f(sum((al == q).mean() * q1[fam == q].mean() for q in F))}, "families of the plan that were not read": sorted(set(al) - set(F)),
       "sign-flip test, share of draws as large": f((null >= k.sum() - 1e-9).mean()),
       "same earlier tool calls": cell(same_seq), "different earlier tool calls": cell(~same_seq), "similarity of the histories (lines), quartiles": [f(x) for x in np.percentile(sim, [0, 25, 50, 75, 100])], "lines that differ, quartiles": [f(x) for x in np.percentile(nl, [0, 25, 50, 75, 100])],
       "more similar half": cell(sim >= med), "less similar half": cell(sim < med), "at most 3 lines differ": cell(nl <= 3), "same calls and at most 3 lines differ": cell(same_seq & (nl <= 3)),
       "simple cues, best sign": {"longer history": f(max(win(ln).mean(), 1 - win(ln).mean())), "more steps": f(max(win(st).mean(), 1 - win(st).mean()))}}
(R / "results/t1/checks/g103_robustness.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
# two examples of what differs
for p in [p for p, n in zip(got, nl) if n <= 3][:3]:
    print("==", p)
    print("\n".join(x[:300] for x in difflib.unified_diff(hist[p, 0][0], hist[p, 1][0], "allowed", "violating", n=0, lineterm="")))
