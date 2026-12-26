#!/usr/bin/env python
"""The chosen eight questions on Claude's stored answers (G78: 200 fresh inputs, 88 questions, 4 answers). Exploratory.
The eight: chosen on all eight open models (development inputs), so Claude played no part. Two checks:
 split: distances from 8 questions against distances from the OTHER 80 questions of the same Claude answers (no question on both sides); random sets of 8 the same way.
 open: against the hidden distances of each open model (the G78 comparison), for all 88, the chosen 8, random 8.
Overall and with kinds removed. -> results/t1/checks/chosen_bank_claude.json"""
import json
import sys
from collections import Counter
from pathlib import Path

_f, _DOC = __file__, __doc__.split("\n")[0]
sys.argv = ["x", "part=none"]
_p = Path(_f).resolve().parent / "355_question_banks.py"
exec(compile(_p.read_text().split("\nif __name__")[0], str(_p), "exec"))
name = {str(q): i for i, q in enumerate(items)}
BANK = json.loads((R / "results/t1/checks/question_banks_choose.json").read_text())
cn = Counter()
for m in M:
    for r_, q in enumerate(BANK[m]["questions chosen by others"][:8]):
        cn[q] += 1 + (8 - r_) / 100
bank = [q for q, _ in cn.most_common(8)]
RR = sorted((json.loads(x) for x in open("/data/models/graybox_ws/outputs/g78/claude.jsonl")), key=lambda r: r["i"])
ix = np.array([r["i"] for r in RR])
c = np.array([[[a[0], a[0] + a[1]] for a in r["counts"]] for r in RR], float)
TH = 2 * np.arcsin(np.sqrt((c[..., 0] + 3 / 8) / (np.maximum(c[..., 1], 1) + 3 / 4)))
P, H, E, kind = load("fresh")
assert len(kind) >= ix.max() + 1, (len(kind), ix.max())
kd = kind[ix]
dk = dk_(kd)


def two(a, b):
    x, y = rk(a), rk(b)
    u, v = dk(x), dk(y)
    return float(rho(x, y)), float(u @ v / np.sqrt((u @ u) * (v @ v)))


b = [name[q] for q in bank]
rng = np.random.default_rng(3570)
rnd = [rng.choice(88, 8, replace=False) for _ in range(200)]
D = lambda q: g.sq_dist(TH[:, q])  # noqa: E731
rest = lambda q: np.setdiff1d(np.arange(88), q)  # noqa: E731
from graybox.battery_v2 import BATTERY_V2  # noqa: E402
assert [str(q) for q in items] == [q for q, _ in BATTERY_V2] and TH.shape == (200, 88)
s0 = two(D(b), D(rest(b)))
sr = np.array([two(D(q), D(rest(q))) for q in rnd])
hid = {m: dH(H[m][:, LAY[m]][ix]) for m in M}
op = {m: {"all 88": two(D(np.arange(88)), hid[m]), "chosen 8": two(D(b), hid[m]), "random 8": np.mean([two(D(q), hid[m]) for q in rnd[:40]], 0).tolist()} for m in M}
bs = []
for _ in range(500):
    s = np.sort(rng.choice(len(ix), len(ix) // 2, replace=False))
    x = np.ix_(s, s)
    A, B_, C_ = D(b)[x], D(np.arange(88))[x], [hid[m][x] for m in M]
    bs.append(np.mean([rho(rk(A), rk(h)) - rho(rk(B_), rk(h)) for h in C_]))
out = {"note": _DOC, "bank": bank, "inputs": len(ix), "columns": ["overall", "kinds removed"],
       "split half: chosen 8 against the other 80": [f4(v) for v in s0], "split half: random 8, mean": [f4(v) for v in sr.mean(0)], "random sets the chosen one beats": [f4((sr[:, j] < s0[j]).mean()) for j in (0, 1)],
       "open models": {m: {k: [f4(x) for x in v] for k, v in r.items()} for m, r in op.items()},
       "mean over open models": {k: [f4(np.mean([op[m][k][j] for m in M])) for j in (0, 1)] for k in ("all 88", "chosen 8", "random 8")},
       "chosen minus all 88": [f4(np.mean(bs)), f4(np.percentile(bs, 2.5)), f4(np.percentile(bs, 97.5))]}
(R / "results/t1/checks/chosen_bank_claude.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
