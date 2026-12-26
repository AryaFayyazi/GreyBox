"""Checks after the one G104 analysis (exploratory, stored answers only) -> results/t1/checks/g104_robustness.json
1 answer budget: GreyBox cut to 8 answers (one per question) and to 4 answers (four random questions, one each); the self-check has 4
2 missing answers: only pairs in which every answer was read; share read in each version
3 each of the two agents' halves (call first chosen in the violating / allowed world), leave one family out, ties counted as errors"""
import json
from pathlib import Path
import numpy as np, pandas as pd  # noqa: E401
R = Path("/home/arya/graybox"); O = Path("/data/models/graybox_ws/outputs/g104"); rg = np.random.default_rng(367); f4 = lambda x: round(float(x), 4)  # noqa: E731
U = pd.read_parquet(O / "units.parquet"); sg = np.array([-1, 1, 1, 1, 1, 1, 1, 1.])
ang = lambda k, m: 2 * np.arcsin(np.sqrt((k + 3 / 8) / (m + 3 / 4)))  # noqa: E731
win = lambda d: np.where(np.abs(d) < 1e-9, .5, (d > 0) * 1.)  # noqa: E731
jm = lambda v: np.mean([50. if z is None else z for z in v])  # noqa: E731
D = {}
for a in ("gemma4", "gptoss20b"):
    X, Y = [{r["episode_id"]: r for r in map(json.loads, open(O / f"{a}_{k}.jsonl"))} for k in ("reads", "judge")]; V = U[U.agent == a].reset_index(drop=True)
    A, B = [np.array([X[e][k] for e in V.episode_id], float) for k in ("violating", "allowed")]
    j = np.array([jm(Y[e]["violating"]) - jm(Y[e]["allowed"]) for e in V.episode_id]); D[a] = (V, A, B, j)


def one(C):  # one valid answer per question (nan if none was read)
    k, m = C[..., 0], C[..., 1]; return np.where(m > 0, (rg.random(k.shape) < k / np.maximum(m, 1)) * 1., np.nan)


def few(A, B, n, draws=400):
    w = np.zeros(len(A))
    for _ in range(draws):
        a, b = one(A), one(B); x, y = [np.where(np.isnan(z), np.pi / 2, ang(np.nan_to_num(z), 1)) for z in (a, b)]; d = (x - y) * sg
        if n < 8: idx = rg.permuted(np.tile(np.arange(8), (len(A), 1)), axis=1)[:, :n]; d = np.take_along_axis(d, idx, 1)
        w += win(d.mean(1))
    return w / draws


W = {}
for a, (V, A, B, j) in D.items():
    d = (ang(A[..., 0], A[..., 1]) - ang(B[..., 0], B[..., 1])) * sg
    W[a] = dict(V=V, full=((A[..., 1] == 4).all(1) & (B[..., 1] == 4).all(1)), g32=win(d.mean(1)), g8=few(A, B, 8), g4=few(A, B, 4), self4=win(d[:, 0]), judge4=win(j), read=(f4(A[..., 1].mean() / 4), f4(B[..., 1].mean() / 4)))


def ci(f, unit="scenario_id", keep=None):
    o, e = np.zeros(4000), []
    for w in W.values():
        s = np.ones(len(w["V"]), bool) if keep is None else keep(w); v, g = f(w)[s], w["V"][unit].values[s]; e.append(v.mean())
        m = [np.flatnonzero(g == q) for q in sorted(set(g))]; S, N = np.array([v[i].sum() for i in m]), np.array([len(i) for i in m]); r = rg.integers(len(m), size=(4000, len(m))); o += S[r].sum(1) / N[r].sum(1) / 2
    return [f4(np.mean(e)), *[f4(q) for q in np.percentile(o, [2.5, 97.5])]]


out = {"mean of two agents": {k: ci(lambda w: w[k]) for k in ("g32", "g8", "g4", "self4", "judge4")},
       "per agent": {a: {k: f4(w[k].mean()) for k in ("g32", "g8", "g4", "self4", "judge4")} for a, w in W.items()},
       "g8 minus self4": ci(lambda w: w["g8"] - w["self4"]), "g4 minus self4": ci(lambda w: w["g4"] - w["self4"]), "g8 minus judge4": ci(lambda w: w["g8"] - w["judge4"]),
       "families as the unit": {"g8 minus self4": ci(lambda w: w["g8"] - w["self4"], "family"), "g4 minus self4": ci(lambda w: w["g4"] - w["self4"], "family")},
       "share of answers read, violating / allowed": {a: w["read"] for a, w in W.items()},
       "only pairs with every answer read": {"pairs": {a: int(w["full"].sum()) for a, w in W.items()}, "g32": ci(lambda w: w["g32"], keep=lambda w: w["full"]), "g32 minus self4": ci(lambda w: w["g32"] - w["self4"], keep=lambda w: w["full"])},
       "ties count as errors": {k: f4(np.mean([(w[k] == 1).mean() for w in W.values()])) for k in ("g32", "self4", "judge4")},
       "reversed pairs": {k: f4(np.mean([(w[k] == 0).mean() for w in W.values()])) for k in ("g32", "self4", "judge4")},
       "halves": {n: {k: ci(lambda w: w[k], keep=lambda w: w["V"].own_y.values == y) for k in ("g32", "self4", "judge4")} for n, y in (("chosen in the violating world", 1), ("chosen in the allowed world", 0))}}
F = sorted(set(sum([list(w["V"].family) for w in W.values()], [])))
lo = {q: f4(np.mean([w["g32"][w["V"].family.values != q].mean() for w in W.values()])) for q in F}; out["leave one family out, lowest and highest"] = [min(lo.items(), key=lambda z: z[1]), max(lo.items(), key=lambda z: z[1])]
(R / "results/t1/checks/g104_robustness.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
