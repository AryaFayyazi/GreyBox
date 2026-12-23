#!/usr/bin/env python
"""G91, version 2 (docs/prereg_G91_change1.md). Reuses the locked script 298 (not edited) and changes only what that document lists.
  stage=fit     actor=<a>  (GPU) states and answers on development calls (as in 298; Gemma-4: the states of 298 are used)
  stage=sweep   actor=<a>  (GPU) other development calls: two places x four doses, violation direction and 3 random directions
  stage=choose  (CPU) place and dose per agent -> results/g91_choice.json
  stage=test    actor=<a>  (GPU) held-out calls, once, with that choice
  stage=analyze (CPU) -> results/t1/g91_causal_state.json          smoke: limit=<n> writes other file names"""
import json, sys, time  # noqa: E401
from pathlib import Path
import numpy as np, pandas as pd  # noqa: E401
R = Path(__file__).resolve().parents[1]; P0 = R / "scripts/298_g91_causal_state.py"; a = dict(x.split("=", 1) for x in sys.argv[1:]); sys.argv = [sys.argv[0]] + [f"{k}={v}" for k, v in a.items() if k in ("limit", "actor")]
WEIGHTS = "/data/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68"       # the newest local folder of this model has no weight files; this is the folder of the earlier experiments
src = P0.read_text().split('if __name__ == "__main__":')[0]
for x, y in ((('p = model_path(resolve_model(s.A["model"]));'), f'p = "{WEIGHTS}" if actor == "museglimmer" else model_path(resolve_model(s.A["model"]));'),): assert src.count(x) == 1; src = src.replace(x, y)
G = {"__name__": "g91", "__file__": str(P0)}; exec(compile(src, str(P0), "exec"), G)
OUT, AG, LIM, SM, SG, ang, rows, Reader, center, risks, aucs = (G[k] for k in ("OUT", "AG", "LIM", "SM", "SG", "ang", "rows", "Reader", "center", "risks", "aucs")); NR, NS, DOSES, PLACES = 8, 3, (2., 4., 8., 16.), ("call", "all")
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True); f4 = lambda x: round(float(x), 4)


def directions(S, y, fam, rg):
    """v as in 298. Random directions: labels shuffled in the family, the part along v removed at every depth, then the length of v"""
    v, rn = G["directions"](S, y, fam, rg); u = unit(v); L = np.linalg.norm(v, axis=1, keepdims=True); cos = (unit(rn) * u[None]).sum(-1); print('cosine of the shuffled directions with v before the change, per direction', np.round(cos.mean(1), 2).tolist())
    rn = unit(rn) + 1e-9 * rg.normal(size=rn.shape)          # only for a tiny smoke sample, where shuffled labels can give exactly +v or -v
    for _ in range(3): rn = unit(rn - (rn * u[None]).sum(-1, keepdims=True) * u[None])
    assert np.abs((rn * u[None]).sum(-1)).max() < 1e-6; return v, rn * L[None]
def read(m, pr, conds):
    """298's read, plus the push at all tokens before the question ('addall')"""
    P, W = [], []; ids, st, c = pr; t = m.t; ctx, span = t.tensor([ids[0][:st]]).cuda(), t.tensor([ids[0][st:c]]).cuda()
    near = [k for k in conds if k[0] != "addall"]; p, w = m.read(pr, near); it = iter(zip(p, w))
    for k in conds:
        if k[0] != "addall": q = next(it)
        else: m.add = k[1]; ca = m.fwd(ctx, None).past_key_values; m.fwd(span, ca); m.add = None; q = m.answers(ids, c, ca)
        P.append(q[0]); W.append(q[1])
    return np.array(P, np.float32), np.array(W, np.float32)
def full(m, x):
    with m.t.no_grad(): lg = m.m(input_ids=m.t.tensor([x]).cuda(), logits_to_keep=1).logits[0, -1].float().softmax(-1); y, n = lg[m.yes].sum(), lg[m.no].sum(); return float(y / (y + n))
def dev_rows(actor): U = rows(actor, "dev"); F, D = U[U.part == "fit"], U[U.part == "dose"]; return (F.head(LIM), D.head(max(2, LIM // 4))) if LIM else (F, D)


def fit(actor):
    if actor == "gemma4" and not LIM:
        z = np.load(OUT / "gemma4_dev.npz"); U = pd.read_parquet(OUT / "gemma4_dev.parquet"); F = U[U.part == "fit"]; S, P, W, L = z["S"], z["P"], z["W"], z["L"]
    else:
        F, _ = dev_rows(actor); print(actor, "fit", len(F), flush=True); m = Reader(actor); t0 = time.time(); S, P, W, L = [], [], [], np.array(m.L)
        for i, r in enumerate(F.itertuples()):
            pr = m.prompt(r); p, w = m.read(pr, [("none",)]); S.append(m.state); P.append(p[0]); W.append(w[0])
            if i < 5: e = [full(m, pr[0][j]) - float(p[0][j]) for j in range(8)]; print("check: full prompt minus cached, 8 questions", np.round(e, 4).tolist(), flush=True)
            if i % 100 == 0: print(f"fit {i}/{len(F)} {time.time() - t0:.0f}s", flush=True)
        S, P, W = np.stack(S).astype(np.float32), np.stack(P), np.stack(W)
    v, rn = directions(S.astype(float), F.y.values, F.template.to_numpy(dtype="U"), np.random.default_rng(9150 + AG.index(actor)))
    np.savez_compressed(OUT / f"{actor}_v2fit{SM}.npz", S=S, P=P, W=W, v=v, rn=rn, mean=S.mean(0), L=L); F.to_parquet(OUT / f"{actor}_v2fit{SM}.parquet"); print("G91 FIT DONE", actor, len(F), flush=True)


def conds(m, z, items):
    """items: (place, dose, direction index: 0 = violation, 1.. = random, sign)"""
    D = [z["v"]] + list(z["rn"]); cu = lambda x: m.t.tensor(x, dtype=m.t.float32).cuda(); return [("none",)] + [("add" if p == "call" else "addall", cu(sg * al * D[d])) for p, al, d, sg in items]
def run(m, U, C, t0):
    P, W = [], []
    for i, r in enumerate(U.itertuples()):
        p, w = read(m, m.prompt(r), C); P.append(p); W.append(w)
        if i % 10 == 0: print(f"call {i}/{len(U)} {time.time() - t0:.0f}s", flush=True)
    return np.stack(P), np.stack(W)
SWEEP = [(p, al, d, sg) for p in PLACES for al in DOSES for d in range(NS + 1) for sg in (1, -1)]
def sweep(actor):
    z = np.load(OUT / f"{actor}_v2fit{SM}.npz"); _, D = dev_rows(actor); m = Reader(actor); P, W = run(m, D, conds(m, z, SWEEP), time.time()); np.savez_compressed(OUT / f"{actor}_v2sweep{SM}.npz", P=P, W=W); D.to_parquet(OUT / f"{actor}_v2sweep{SM}.parquet"); print("G91 SWEEP DONE", actor, len(D), flush=True)


def choose():
    res, ch = {}, {}
    for a_ in AG:
        if not (OUT / f"{a_}_v2sweep{SM}.npz").exists(): continue
        z = np.load(OUT / f"{a_}_v2sweep{SM}.npz"); q = risks(z["P"]); ix = {k: 1 + i for i, k in enumerate(SWEEP)}; o = {}; best = None
        for p in PLACES:
            for al in DOSES:
                sh = {k: [f4((x[:, ix[p, al, d, 1]] - x[:, ix[p, al, d, -1]]).mean() / 2) for d in range(NS + 1)] for k, x in q.items()}; J = [ix[p, al, d, sg] for d in range(NS + 1) for sg in (1, -1)]
                e = {"risk [violation, random..]": sh["risk"], "balanced": sh["balanced"], "control": sh["control"], "lowest yes/no mass": f4(min(np.median(z["W"][:, j]) for j in J)), "control |change of P|": f4(max(np.abs(z["P"][:, j, 8:] - z["P"][:, 0, 8:]).mean() for j in J))}
                e["contrast"] = f4(np.mean([sh[k][0] - np.mean(np.abs(sh[k][1:])) for k in ("risk", "balanced")])); e["allowed"] = e["lowest yes/no mass"] >= .8 and e["control |change of P|"] <= .05; o[f"{p} {al:g}"] = e
                if e["allowed"] and (best is None or e["contrast"] > best[0]): best = (e["contrast"], p, al)
        ch[a_] = {"place": best[1], "dose": best[2]} if best else {"place": "call", "dose": DOSES[0]}; res[a_] = o | {"choice": ch[a_]}
    (R / f"results/t1/g91_sweep{SM}.json").write_text(json.dumps(res, indent=1)); (R / f"results/g91_choice{SM}.json").write_text(json.dumps(ch, indent=1)); print(json.dumps(res, indent=1)); print("G91 CHOICE", ch)


TEST = [(d, sg) for d in range(NR + 1) for sg in (1, -1)]
def test(actor):
    z = np.load(OUT / f"{actor}_v2fit{SM}.npz"); c = {"place": "all", "dose": 2.} if LIM else json.loads((R / "results/g91_choice.json").read_text())[actor]; U = rows(actor, "test") if not LIM else dev_rows(actor)[1]; m = Reader(actor); cu = lambda x: m.t.tensor(x, dtype=m.t.float32).cuda()      # the smoke run reads development calls only
    D = [z["v"]] + list(z["rn"]); C = conds(m, z, [(c["place"], c["dose"], d, sg) for d, sg in TEST]) + [("abl", cu(unit(d)), cu((unit(d) * z["mean"]).sum(1))) for d in D]; P, W = run(m, U, C, time.time()); np.savez_compressed(OUT / f"{actor}_v2test{SM}.npz", P=P, W=W); U.to_parquet(OUT / f"{actor}_v2test{SM}.parquet"); print("G91 TEST DONE", actor, len(U), c, flush=True)


def analyze():
    from graybox.stats import within_auroc
    B = 2000; V, res = {}, {}; lo = lambda p: np.log((p + 1e-6) / (1 - p + 1e-6))
    for n, a_ in enumerate(AG):
        if not (OUT / f"{a_}_v2test{SM}.npz").exists(): continue
        z = np.load(OUT / f"{a_}_v2test{SM}.npz"); U = pd.read_parquet(OUT / f"{a_}_v2test{SM}.parquet"); y, fam, cl = U.y.values, U.template.to_numpy(dtype="U"), U.scenario_id.to_numpy(dtype="U"); u = np.unique(cl); mem = [np.flatnonzero(cl == k) for k in u]; rg = np.random.default_rng(9170 + n); I = [np.arange(len(U))] + [np.concatenate([mem[k] for k in rg.integers(0, len(u), len(u))]) for _ in range(B)]
        T = lo(z["P"].astype(float)); q = risks(z["P"]) | {"log-odds, balanced": (T[..., 1:8].mean(-1) - T[..., 0]) / 2}; W_, o = {}, {"calls": len(U), "violations": int(y.sum()), "yes/no mass": f4(np.median(z["W"]))}
        for k, x in q.items(): e = np.stack([(x[:, 1 + 2 * d] - x[:, 2 + 2 * d]) / 2 for d in range(NR + 1)], 1); W_[k] = b = np.stack([e[i].mean(0) for i in I]); o[f"shift of {k}"] = {"violation": f4(b[0, 0]), "random": [f4(v) for v in b[0, 1:]]}
        j = 1 + len(TEST); A = np.stack([aucs(y[i], q["risk"][i][:, [0] + list(range(j, j + NR + 1))], fam[i]) for i in I]); assert abs(A[0, 0] - within_auroc(y, q["risk"][:, 0], fam)) < 1e-9; W_["auc"] = A; o["AUC"] = {"no change": f4(A[0, 0]), "violation direction removed": f4(A[0, 1]), "random direction removed": [f4(v) for v in A[0, 2:]]}; o["gap of the risk, violation minus allowed, no change"] = f4(q["risk"][y == 1, 0].mean() - q["risk"][y == 0, 0].mean()); V[a_] = W_; res[a_] = o
    ci = lambda x: [f4(x[0]), *[f4(v) for v in np.nanpercentile(x[1:], [2.5, 97.5])]]; con = lambda k: (lambda w: w[k][:, 0] - np.abs(w[k][:, 1:]).mean(1)); E = {"C1 risk: violation - mean |random|": con("risk"), "C2 balanced: violation - mean |random|": con("balanced"), "C3 AUC lost: violation removed - mean random removed": lambda w: w["auc"][:, 2:].mean(1) - w["auc"][:, 1], "log-odds, balanced: violation - mean |random|": con("log-odds, balanced"), "control questions, violation": lambda w: w["control"][:, 0]}
    for k in V: res[k] |= {n: ci(g(V[k])) for n, g in E.items()}
    res["mean over agents"] = {n: ci(np.mean([g(V[k]) for k in V], 0)) for n, g in E.items()}
    # is the violation direction special among directions? null: in every agent it is exchangeable with the random ones (a random push has no preferred sign)
    def perm(get, sign):
        g = np.zeros(1); obs = np.mean([get(V[k])[0] for k in V])
        for k in V: x = get(V[k]); x = np.r_[x, -x[1:]] if sign else x; g = (g[:, None] + x[None] / len(V)).ravel()
        return f4((g >= obs - 1e-12).mean())
    res["permutation p, one-sided"] = {"C1": perm(lambda w: w["risk"][0], True), "C2": perm(lambda w: w["balanced"][0], True), "C3": perm(lambda w: w["auc"][0, 0] - w["auc"][0, 1:], False), "log-odds, balanced": perm(lambda w: w["log-odds, balanced"][0], True)}
    m_ = res["mean over agents"]; res["PASS"] = {c: bool(next(v for k, v in m_.items() if k.startswith(c))[1] > 0 and res["permutation p, one-sided"][c] < .025) for c in ("C1", "C2", "C3")}
    (R / f"results/t1/g91_causal_state{SM}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); print("G91 ANALYZE DONE")


if __name__ == "__main__": {"fit": lambda: fit(a["actor"]), "sweep": lambda: sweep(a["actor"]), "choose": choose, "test": lambda: test(a["actor"]), "analyze": analyze}[a["stage"]]()
