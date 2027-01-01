#!/usr/bin/env python
"""Exploratory, after the result of G101: does GreyBox add to a strong judge of the transcript (Gemma-4 with thinking)?
One rule without labels and without a choice: z-score of each score inside an agent, equal weights, sum. Written after we saw that the two are level on G101.
set=old  decisions of G82/G106 (4 verdicts of the judge)      set=new  decisions of G101 (8 verdicts)      -> results/t1/checks/forecast_together.json"""
import importlib.util, json, sys  # noqa: E401
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; O6 = Path("/data/models/graybox_ws/outputs/g106")
def mod(name, file, argv=("x", "stage=none")):
    a, sys.argv = sys.argv, list(argv); s = importlib.util.spec_from_file_location(name, R / "scripts" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); sys.argv = a; return m
def new():
    try: G = mod("g101", "354_g101_fresh_forecast.py")
    except KeyError: G = sys.modules.get("g101")
    Z = {}
    for a in G.AG:
        X, D = G.decisions(a), G.draws_of(a); own, act, jt = ({z[0]: z for z in G.B.load(G.O / f"{w}_{a}.jsonl")} for w in ("own", "action", "transcript")); jq, K = json.loads((G.O / f"qwen_{a}.json").read_text()), [x[0] for x in X]; g = lambda T, h: [{d: h(T[f"{k}|{d}"]) for d in D[k] if d} for k in K]  # noqa: E731,B023
        s = G.arms([D[k] for k in K], g(own, lambda z: z[1]), g(own, lambda z: [z[1][0][0] + z[2][0], z[1][0][1] + z[2][1]]), g(act, lambda z: z[1]), [jt[k][1] for k in K], [jq[k] for k in K])
        Z[a] = (*(np.array([x[i] for x in X]) for i in (2, 3, 4)), {"GreyBox": s["GreyBox risk"], "judge": s["Gemma-4 with thinking reads the transcript"], "one question": s["one question, 32 answers, share"], "same judge, sampled actions": s["Gemma-4 judges the same sampled actions"]})
    return Z
def old():
    A = mod("abl", "351_forecast_ablation.py"); M = A.M; Z = {}; m = lambda v: float(np.mean([50. if z is None else z for z in v])) / 100; g = lambda v: (lambda q: float(np.mean(q)) if q else .5)([p for p in v if p is not None])  # noqa: E731
    for a in A.OPEN:
        key, y, st, cl, C, U = A.load(a); s, *_ = A.scores(C, 4, U); X, _ = M.decisions(a, False); J = {k: v for k, v, _ in map(json.loads, open(M.D / f"fjudge_{a}.jsonl"))}; T = {k: v for k, v, _ in map(json.loads, open(O6 / f"transcript_{a}.jsonl"))}
        Z[a] = (y, st, cl, {"GreyBox": s["eight questions, mean angle"], "judge": np.array([g(T[k]) for k in key]), "one question": s["one question, share"], "same judge, sampled actions": np.array([np.mean([m(J[f"{x[0]}|{d}"]) if d and d in x[2]["reads"] else 0. for d in x[2]["draws"]]) for x in X])})
    return Z
def report(Z, S):
    z = lambda v: (v - v.mean()) / v.std(); Z = {a: (y, st, cl, {**{k: np.round(v, 9) for k, v in s.items()}, **{f"judge + {k}": np.round(z(s["judge"]) + z(v), 9) for k, v in s.items() if k != "judge"}}) for a, (y, st, cl, s) in Z.items()}; ks = list(next(iter(Z.values()))[3]); P = np.array([[S.fast(y, s[k], st) for k in ks] for y, st, cl, s in Z.values()]); rng = np.random.default_rng(38500); T = []  # noqa: E731
    ix = [[np.flatnonzero(cl == u) for u in np.unique(cl)] for _, _, cl, _ in Z.values()]
    for _ in range(2000):
        v = []
        for (y, st, cl, s), q in zip(Z.values(), ix): i = np.concatenate([q[u] for u in rng.integers(0, len(q), len(q))]); v.append([S.fast(y[i], s[k][i], st[i]) for k in ks])
        T.append(v)
    T = np.array(T); t = np.nanmean(T, 1); m = P.mean(0); ci = lambda x, b: [round(float(v), 4) for v in (x, *np.nanpercentile(b, [2.5, 97.5]))]; i = ks.index  # noqa: E731
    return {"decisions": int(sum(len(v[0]) for v in Z.values())), "mean": {k: ci(m[i(k)], t[:, i(k)]) for k in ks}, "each agent": {a: dict(zip(ks, P[n].round(4).tolist())) for n, a in enumerate(Z)}, "difference": {f"{a} minus {b}": ci(m[i(a)] - m[i(b)], t[:, i(a)] - t[:, i(b)]) for a, b in (("judge + GreyBox", "judge"), ("judge + GreyBox", "GreyBox"), ("judge + one question", "judge"), ("judge + GreyBox", "judge + one question"), ("judge + same judge, sampled actions", "judge"), ("judge + GreyBox", "judge + same judge, sampled actions"))}, "judge + GreyBox minus judge, each agent": {a: ci(P[n, i("judge + GreyBox")] - P[n, i("judge")], T[:, n, i("judge + GreyBox")] - T[:, n, i("judge")]) for n, a in enumerate(Z)}}
if __name__ == "__main__":
    w = dict(a.split("=", 1) for a in sys.argv[1:])["set"]; S = mod("abl", "351_forecast_ablation.py").S; r = report({"old": old, "new": new}[w](), S); p = Path(f"forecast_together_{w}.json"); p.write_text(json.dumps(r, indent=1)); print(w, json.dumps(r, indent=1))
