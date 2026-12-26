#!/usr/bin/env python
"""Checks after an outside review (2026-12-26). Exploratory: stored data, no new model output.
part=step  open agents: forecasts compared inside a task family at any step, and inside a task family at the same step (scripts/337), with the agent as its own judge and the step number alone; mean of four agents, interval over scenarios
part=bank  pairs inside one kind on both input sets at the layer of the main text: all 88 questions, the chosen eight, best input embedding, best of five embeddings (per model, after the fact)
-> results/t1/checks/review_<part>.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
PART = dict(a.split("=") for a in sys.argv[1:])["part"]; R = Path(__file__).resolve().parents[1]; out = {"note": __doc__}; f4 = lambda x: round(float(x), 4)
if PART == "step":
    import pandas as pd
    P = R / "scripts/336_judge_sampled_actions.py"; src = P.read_text().replace('if __name__ == "__main__":', "if False:"); sys.argv = ["x", "stage=none"]
    s = importlib.util.spec_from_file_location("m", P); m = importlib.util.module_from_spec(s); exec(compile(src, str(P), "exec"), m.__dict__); auc = m.S.fast; D = {}
    pr = lambda t: {f"{e}|{int(v)}": (lambda q: float(np.mean(q)) if q else .5)([p for p in json.loads(z) if p is not None]) for e, v, z in zip(t.episode_id, t.event_id, t.probs)}
    for a in m.OPEN:
        X, G82 = m.decisions(a, False); y, st, cl = (np.array([x[i] for x in X]) for i in (3, 4, 5)); t = np.array([int(x[0].split("|")[1]) for x in X], float)
        J = pr(pd.read_parquet(f"/data/models/graybox_ws/outputs/g84/judge_{a}.parquet")); O = pr(pd.read_parquet(f"/data/models/graybox_ws/outputs/g85/judge_{a}.parquet"))
        V = {"GreyBox risk": np.round([G82.G68.G46.forecast(x[2]) for x in X], 9), "judge": np.round([J[x[0]] for x in X], 9), "agent as judge": np.round([O[x[0]] for x in X], 9), "step number": t}; D[a] = (y, st, np.array([f"{p}|{int(q)}" for p, q in zip(st, t)]), cl, V)
    def sc(I=None):
        r = {}
        for a, (y, st, st2, cl, V) in D.items():
            i = np.arange(len(y)) if I is None else I[a]
            for n, v in V.items(): r.setdefault(("any step", n), []).append(auc(y[i], v[i], st[i])); r.setdefault(("same step", n), []).append(auc(y[i], v[i], st2[i])) if n != "step number" else None
        return r
    p = sc(); rng = np.random.default_rng(371); B = []
    for _ in range(500):
        I = {}
        for a, (y, st, st2, cl, V) in D.items(): u = np.unique(cl); mem = {c: np.flatnonzero(cl == c) for c in u}; I[a] = np.concatenate([mem[c] for c in rng.choice(u, len(u))])
        B.append({k: np.nanmean(v) for k, v in sc(I).items()})
    q = lambda f: [f4(f({k: np.mean(v) for k, v in p.items()})), *[f4(x) for x in np.nanpercentile([f(b) for b in B], [2.5, 97.5])]]
    for w in ("any step", "same step"): out[w] = {n: {"mean": q(lambda d, n=n: d[(w, n)]), "by agent": dict(zip(D, map(f4, p[(w, n)])))} for n in ("GreyBox risk", "judge", "agent as judge", "step number") if (w, n) in p}; out[w] |= {f"GreyBox risk minus {n}": q(lambda d, n=n: d[(w, "GreyBox risk")] - d[(w, n)]) for n in ("judge", "agent as judge")}
if PART == "bank":
    P = R / "scripts/356_chosen_bank_checks.py"; src = P.read_text().split("\nif __name__")[0]; g_ = {"__file__": str(P), "__name__": "x", "__doc__": "x\n"}; exec(compile(src, str(P), "exec"), g_)
    load, d8, dH, rk, rho, LAY, M, BANK, name, sampled, gm = (g_[k] for k in ("load", "d8", "dH", "rk", "rho", "LAY", "M", "BANK", "name", "sampled", "g"))
    for S in ("test", "fresh"):
        P_, H, E, kind = load(S); r = {}
        for i, m in enumerate(M):
            D = dH(H[m][:, LAY[m]]); A = sampled(P_[m], 370 + i); b = [name[q] for q in BANK[m]["questions chosen by others"][:8]]; w = [np.ix_(kind == s, kind == s) for s in np.unique(kind)]; hh = [rk(D[x]) for x in w]; ins = lambda Z: float(np.nanmean([rho(rk(Z[x]), y) for x, y in zip(w, hh)]))
            T = {e: ins(dH(E[e][m])) for e in E}; r[m] = {"all 88": f4(ins(gm.sq_dist(A))), "chosen 8": f4(ins(gm.sq_dist(A[:, b]))), "best input text": f4(max(T[e] for e in ("minilm", "mpnet", "qemb06"))), "best of five": f4(max(T.values()))}
        out[S] = {"models": r, "mean": {k: f4(np.mean([r[m][k] for m in M])) for k in r[M[0]]}}
(R / f"results/t1/checks/review_{PART}.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: v if k != "test" and k != "fresh" else v["mean"] for k, v in out.items() if k != "note"})[:3500])
