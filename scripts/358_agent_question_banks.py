#!/usr/bin/env python
"""Which question bank reads the hidden state of an agent, and which one finds violations? Exploratory; stored data (G43: 200 calls per agent, 40 questions x 4 answers; hidden state at the pending call).
Banks of 8 out of 40 (32 questions on the situation, 8 policy questions), rules fixed before the first run:
  policy     the eight policy questions of GreyBox
  situation  random 8 of the 32 situation questions (200 draws)
  random     random 8 of all 40 (200 draws)
  redundant  the question with the largest mean |correlation| to the others, plus its 7 most correlated questions
  diverse    greedy: next question has the smallest largest |correlation| to the chosen ones (starts at the largest variance)
  state      greedy on the hidden distances of the THREE OTHER agents (mean Spearman), never on this agent and never on labels
Per bank: recovery = Spearman of the angle distances with the cosine distances of the hidden state (layer index 3), all pairs, and pairs inside a task family;
detection = AUC inside a family of the distance to the typical reading (no direction, no label). Policy questions also with their signed mean (the risk). Bootstrap over scenarios.
python scripts/358_agent_question_banks.py -> results/t1/checks/agent_question_banks.json"""
import importlib.util
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "scripts"), "/home/arya/new_safety/cape/src", "/home/arya/new_safety/cape/scripts"]
from graybox.stats import within_auroc  # noqa: E402


def mod(n, f):
    s = importlib.util.spec_from_file_location(n, R / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


G36 = mod("g36", "scripts/209_g36_decision_triangulation.py")
G43 = mod("g43", "scripts/219_g43_situation_battery.py")
L = G36._mod("m171", "scripts/171_decision_greybox_LOCKED.py")
AG = ["gemma4", "gptoss20b", "qwen38", "museglimmer"]
SG = np.array([-1, 1, 1, 1, 1, 1, 1, 1])
cn = lambda s: np.array([json.loads(x) if isinstance(x, str) else x for x in s], float)  # noqa: E731
ang = lambda c: 2 * np.arcsin(np.sqrt((c[..., 0] + 3 / 8) / (c[..., 1] + 3 / 4)))  # noqa: E731


def load(a):
    U, H = L.states(a)
    key = {k: i for i, k in enumerate(zip(U.episode_id, U.event_id.astype(int)))}
    C, T = pd.read_parquet(G43.OUT / f"{a}.parquet"), G43.calls(a)
    assert (T.episode_id.values == C.episode_id.values).all()
    ix = np.array([key[(e, int(v))] for e, v in zip(C.episode_id, C.event_id)])
    h = np.asarray(H[ix, G36.DLAYER], float)
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    return {"X": np.hstack([ang(cn(C.counts)), ang(cn(C.counts32))]), "D": 1 - h @ h.T, "y": C.y.values.astype(int), "f": np.array(list(T.template)).astype(str), "c": np.array(list(T.scenario_id)).astype(str)}


def z(v):
    v = rankdata(v)
    return (v - v.mean()) / v.std()


def rec(d, b, i=None):
    i = np.arange(len(d["y"])) if i is None else i
    X, D, f = d["X"][np.ix_(i, b)], d["D"][np.ix_(i, i)], d["f"][i]
    u = np.triu_indices(len(i), 1)
    A = ((X[u[0]] - X[u[1]]) ** 2).sum(1)
    w = f[u[0]] == f[u[1]]
    y = D[u]
    return float(z(A) @ z(y) / len(y)), float(z(A[w]) @ z(y[w]) / w.sum())


def det(d, b, i=None):
    i = np.arange(len(d["y"])) if i is None else i
    X = d["X"][i][:, b]
    s = np.round(((X - np.median(X, 0)) ** 2).sum(1), 9)
    return float(within_auroc(d["y"][i], s, d["f"][i]))


def greedy(ds, k=8):
    P = []
    for d in ds:
        u = np.triu_indices(len(d["y"]), 1)
        P.append((((d["X"][u[0]] - d["X"][u[1]]) ** 2).astype(np.float32), z(d["D"][u])))
    b = []
    for _ in range(k):
        best = (-9, None)
        for q in range(40):
            if q not in b:
                v = np.mean([z(S[:, b + [q]].sum(1)) @ y / len(y) for S, y in P])
                best = max(best, (v, q))
        b.append(best[1])
    return b


def one(a):
    A = {x: load(x) for x in AG}
    d = A[a]
    rng = np.random.default_rng(3580 + AG.index(a))
    c = np.nan_to_num(np.abs(np.corrcoef(d["X"].T)))
    np.fill_diagonal(c, 0)
    s = int(c.mean(1).argmax())
    div = [int(d["X"].var(0).argmax())]
    while len(div) < 8:
        r = c[:, div].max(1)
        r[div] = 9
        div.append(int(r.argmin()))
    B = {"policy": list(range(8)), "redundant": [s] + [int(q) for q in np.argsort(-c[s])[:7]], "diverse": div, "state": greedy([A[x] for x in AG if x != a]), "all 40": list(range(40))}
    rnd = {"random": [rng.choice(40, 8, replace=False) for _ in range(200)], "situation": [rng.choice(np.arange(8, 40), 8, replace=False) for _ in range(200)]}
    o = {k: [*rec(d, b), det(d, b)] for k, b in B.items()}
    o.update({k: np.mean([[*rec(d, b), det(d, b)] for b in v], 0).tolist() for k, v in rnd.items()})
    risk = lambda i: float(within_auroc(d["y"][i], np.round((d["X"][i][:, :8] * SG).mean(1), 9), d["f"][i]))  # noqa: E731
    o["policy, signed mean"] = [None, None, risk(np.arange(len(d["y"])))]
    mem = [np.flatnonzero(d["c"] == k) for k in np.unique(d["c"])]
    bs = []
    for _ in range(300):
        i = np.concatenate([mem[k] for k in rng.integers(len(mem), size=len(mem))])
        dp = det(d, B["policy"], i)
        bs.append([dp, det(d, B["state"], i), np.mean([det(d, b, i) for b in rnd["situation"][:15]]), np.mean([det(d, b, i) for b in rnd["random"][:15]]), det(d, B["diverse"], i), det(d, B["redundant"], i), risk(i)])
    return a, o, {k: [int(q) for q in b] for k, b in B.items()}, np.array(bs)


if __name__ == "__main__":
    with get_context("fork").Pool(4) as p:
        O_ = p.map(one, AG)
    keys = list(O_[0][1])
    bs = np.nanmean([o[3] for o in O_], 0)
    ci = lambda v: [round(float(x), 4) for x in (v.mean(), *np.percentile(v, [2.5, 97.5]))]  # noqa: E731
    pt = {k: float(np.mean([o[1][k][2] for o in O_])) for k in keys}                          # point values; the bootstrap gives only the interval
    dif = lambda x, k, j, m: [round(pt[x] - pt[k], 4), *[round(float(q), 4) for q in np.percentile(bs[:, m] - bs[:, j], [2.5, 97.5])]]  # noqa: E731
    out = {"note": __doc__.split("\n")[0], "columns": ["recovery, all pairs", "recovery, inside a family", "detection AUC"], "banks": {o[0]: o[2] for o in O_},
           "mean": {k: [None if O_[0][1][k][j] is None else round(float(np.mean([o[1][k][j] for o in O_])), 4) for j in range(3)] for k in keys},
           "agents": {o[0]: {k: [None if v is None else round(v, 4) for v in x] for k, x in o[1].items()} for o in O_},
           "detection, policy distance minus": {n: dif("policy", n, j, 0) for j, n in ((1, "state"), (2, "situation"), (3, "random"), (4, "diverse"), (5, "redundant"))}, "detection, signed mean minus policy distance": dif("policy, signed mean", "policy", 0, 6)}
    (R / "results/t1/checks/agent_question_banks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "banks"}, indent=0))
