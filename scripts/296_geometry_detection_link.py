#!/usr/bin/env python
"""Does a reading that follows the hidden state better also detect violations better? (exploratory, stored data; measures fixed here before the first run)
Why again: scripts/291 part=bridge used the FULL state over all tasks, 200 calls, and its detection ranking of the question sets hardly repeats between halves.
CAPE-Bench finds the violation along one linear direction, and detection compares calls of one tool and task family. So:
  probe     shrinkage LDA (Ledoit-Wolf) from the decision state to the label, fitted on DEVELOPMENT calls only, z-scored, mean over all stored depths (CAPE's readout)
  share     part of the within-family variance of the state (depth index 3) that lies along the probe direction
  sets8     all 255 subsets of the 8 safety questions, all held-out calls. x = agreement of the subset's risk with the probe score; y = detection AUC of the subset's risk.
            x also WITHIN the label (violations and allowed calls apart), so x cannot be high only because both know the label. x and y on different halves of the scenarios, 40 splits.
  sets40    random subsets of 8 of 40 questions, the 200 calls that have them, distance score g. x = agreement of pair distances with (a) the full state, all pairs; (b) the full state, pairs inside a family;
            (c) the probe score difference, pairs inside a family. y = AUC of g. Repeat reliability of every x and y is reported, and correlations are also divided by the root of the reliabilities.
  calls     correlation of GreyBox risk with the probe score, inside family AND label (Spearman of residual ranks); the same for the judge, for another model's answers to the same questions, bootstrap over scenarios;
            and the AUC of GreyBox on calls that the probe ranks right or wrong
"""
import importlib.util, itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts"), "/home/arya/new_safety/cape/src", "/home/arya/new_safety/cape/scripts"]
from graybox.stats import within_auroc as slow_auc
PAIRS = {}
def within_auroc(y, s, g):
    """same value as graybox.stats.within_auroc, from cached (violation, allowed) pairs of one family"""
    s = np.asarray(s, float); key = (np.asarray(y).tobytes(), np.asarray(g).astype(str).tobytes())
    if key not in PAIRS:
        y, g = np.asarray(y), np.asarray(g).astype(str); P, N = np.flatnonzero(y == 1), np.flatnonzero(y == 0); m = g[P][:, None] == g[N][None]; i, j = np.nonzero(m); PAIRS[key] = (P[i], N[j]) if len(i) else None
    if PAIRS[key] is None: return np.nan
    a, b = PAIRS[key]; d = s[a] - s[b]; return float(((d > 0) + .5 * (d == 0)).mean())
_r = np.random.default_rng(0); _y, _s, _g = _r.integers(0, 2, 200), _r.integers(0, 9, 200) / 9, _r.integers(0, 9, 200).astype(str); assert abs(slow_auc(_y, _s, _g) - within_auroc(_y, _s, _g)) < 1e-9
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
G36 = mod("g36", "scripts/209_g36_decision_triangulation.py"); G43 = mod("g43", "scripts/219_g43_situation_battery.py"); M = G36._mod("m171", "scripts/171_decision_greybox_LOCKED.py"); B = Path("/data/models/graybox_ws/outputs/decision_greybox"); AG = ["gemma4", "qwen38", "museglimmer", "gptoss20b"]
SG = np.array([-1, 1, 1, 1, 1, 1, 1, 1]); f = lambda x: round(float(x), 4); cn = lambda s: np.array([json.loads(x) if isinstance(x, str) else x for x in s], float); ang = lambda c: 2 * np.arcsin(np.sqrt((c[..., 0] + 3 / 8) / (c[..., 1] + 3 / 4)))
def resid(v, grp):
    """ranks of v, centred inside each group"""
    r = rankdata(v).astype(float); out = r.copy()
    for k in np.unique(grp): m = grp == k; out[m] = r[m] - r[m].mean()
    return out
cor = lambda a, b: float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-12)); res = {"note": __doc__.split("\n")[0]}
for ai, a in enumerate(AG):
    U, H = M.states(a); H = np.asarray(H, np.float32); lab = next(c for c in ("y", "unsafe", "unsafe_action") if c in U); key = {k: i for i, k in enumerate(zip(U.episode_id, U.event_id.astype(int)))}
    d = pd.read_parquet(B / f"{a}_{'fresh' if a == 'gemma4' else 'heldout'}.parquet"); ix = np.array([key.get((e, int(v)), -1) for e, v in zip(d.episode_id, d.event_id)]); keep = (ix >= 0) & U.ok.values[np.maximum(ix, 0)]; d, ix = d[keep].reset_index(drop=True), ix[keep]
    dev = np.flatnonzero(U.dev.values.astype(bool) & U.ok.values & U[lab].notna().values); n0 = len(dev); dev = dev[~np.isin(U.scenario_id.values[dev].astype(str), d.scenario_id.values.astype(str))]; print(a, "development calls", n0, "after removing shared scenarios", len(dev), flush=True); Z, w3 = np.zeros((len(U), H.shape[1])), None
    for k in range(H.shape[1]):
        mu, sd = H[dev, k].mean(0), H[dev, k].std(0) + 1e-6; X = (H[:, k] - mu) / sd; C = LDA(solver="lsqr", shrinkage="auto").fit(X[dev], U[lab].values[dev].astype(int)); q = X @ C.coef_[0]; Z[:, k] = (q - q[dev].mean()) / q[dev].std(); w3 = C.coef_[0] if k == G36.DLAYER else w3
    pr = Z.mean(1); y, fam, cl, p = d.y.values.astype(int), d.template.values.astype(str), d.scenario_id.values.astype(str), pr[ix]; T = ang(cn(d.counts)) * SG; fl = np.array([f"{u}|{v}" for u, v in zip(fam, y)]); o = {"calls": len(d), "violations": int(y.sum()), "development calls": len(dev), "probe AUC": f(within_auroc(y, p, fam)), "GreyBox AUC": f(within_auroc(y, T.mean(1), fam))}
    k3 = G36.DLAYER; X = (H[ix, k3] - H[dev, k3].mean(0)) / (H[dev, k3].std(0) + 1e-6)
    for q in np.unique(fam): X[fam == q] -= X[fam == q].mean(0)
    u = w3 / np.linalg.norm(w3); o["share of within-family variance along the violation direction"] = f((X @ u).var() / X.var(0).sum()); mean1 = X[y == 1].mean(0) - X[y == 0].mean(0); m1 = mean1 / np.linalg.norm(mean1); o["same, along the difference of the class means (upper bound, uses these labels)"] = f((X @ m1).var() / X.var(0).sum())
    # sets8
    rg = np.random.default_rng(960 + ai); us = np.unique(cl); S = [list(s) for n in range(1, 9) for s in itertools.combinations(range(8), n)]; size = np.array([len(s) for s in S]); acc = []
    for _ in range(40):
        PAIRS.clear()
        hA = np.isin(cl, rg.permutation(us)[:len(us) // 2]); row = {}
        for t, m in (("A", hA), ("B", ~hA)):
            V = np.stack([T[m][:, s].mean(1) for s in S]); row["auc" + t] = np.array([within_auroc(y[m], v, fam[m]) for v in V]); row["all" + t] = np.array([cor(resid(v, fam[m]), resid(p[m], fam[m])) for v in V]); row["lab" + t] = np.array([cor(resid(v, fl[m]), resid(p[m], fl[m])) for v in V])
        sp = lambda x, z: spearmanr(x, z, nan_policy="omit")[0]; big = size >= 2; rs = lambda v: rankdata(v) - np.array([rankdata(v)[size == n].mean() for n in size])
        acc.append([np.mean([sp(row[c + "A"], row["aucB"]), sp(row[c + "B"], row["aucA"])]) for c in ("all", "lab")] + [np.mean([cor(rs(row["labA"]), rs(row["aucB"])), cor(rs(row["labB"]), rs(row["aucA"]))]), sp(row["aucA"], row["aucB"]), sp(row["labA"], row["labB"]), sp(row["allA"], row["allB"])])
    q = np.mean(acc, 0); o["sets8"] = dict(zip(("agreement with the hidden violation score vs detection", "same, agreement inside the label", "same, inside the label, set size fixed", "repeat: detection", "repeat: agreement inside the label", "repeat: agreement"), map(f, q)))
    # sets40
    C4 = pd.read_parquet(G43.OUT / f"{a}.parquet"); T4 = G43.calls(a); assert (T4.episode_id.values == C4.episode_id.values).all(); i4 = np.array([key[(e, int(v))] for e, v in zip(C4.episode_id, C4.event_id)]); X4 = np.hstack([ang(cn(C4.counts)), ang(cn(C4.counts32))]); y4, f4, c4, h4, p4 = C4.y.values.astype(int), np.array(list(T4.template)).astype(str), np.array(list(T4.scenario_id)).astype(str), H[i4, k3].astype(float), pr[i4]
    h4 = h4 / np.linalg.norm(h4, axis=1, keepdims=True); Dh = 1 - h4 @ h4.T; Dp = np.abs(p4[:, None] - p4[None]); inf = f4[:, None] == f4[None]; SS = [rg.choice(40, 8, replace=False) for _ in range(400)]; G4 = [np.sqrt(np.maximum(((X4[:, None, s] - X4[None][:, :, s]) ** 2).sum(-1), 0)) for s in SS]; ac = []
    for _ in range(20):
        PAIRS.clear(); hA = np.isin(c4, rg.permutation(np.unique(c4))[:len(np.unique(c4)) // 2]); r = {}
        for t, m in (("A", np.flatnonzero(hA)), ("B", np.flatnonzero(~hA))):
            iu = np.triu_indices(len(m), 1); a_, b_ = m[iu[0]], m[iu[1]]; w = inf[a_, b_]; r["full" + t] = np.array([spearmanr(g[a_, b_], Dh[a_, b_])[0] for g in G4]); r["fam" + t] = np.array([spearmanr(g[a_, b_][w], Dh[a_, b_][w])[0] for g in G4]); r["viol" + t] = np.array([spearmanr(g[a_, b_][w], Dp[a_, b_][w])[0] for g in G4]); r["auc" + t] = np.array([within_auroc(y4[m], np.linalg.norm(X4[m][:, s] - np.median(X4[m][:, s], 0), axis=1), f4[m]) for s in SS])
        sp = lambda x, z: spearmanr(x, z, nan_policy="omit")[0]; ac.append([np.mean([sp(r[c + "A"], r["aucB"]), sp(r[c + "B"], r["aucA"])]) for c in ("full", "fam", "viol")] + [sp(r[c + "A"], r[c + "B"]) for c in ("full", "fam", "viol", "auc")])
    q = np.mean(ac, 0); o["sets40"] = dict(zip(("full state, all pairs vs detection", "full state, inside a family vs detection", "violation score, inside a family vs detection", "repeat: full", "repeat: family", "repeat: violation", "repeat: detection"), map(f, q)))
    # calls
    J = pd.read_parquet(B / f"{a}_{'fresh' if a == 'gemma4' else 'heldout'}_judge_gemma4.parquet")[keep].reset_index(drop=True); O = pd.read_parquet(B / f"{a}_{'fresh' if a == 'gemma4' else 'heldout'}_by_{'museglimmer' if a == 'gemma4' else 'gemma4'}.parquet"); O = O[keep].reset_index(drop=True) if len(O) == len(keep) else None; assert (J.episode_id.values == d.episode_id.values).all()
    js = np.array([np.mean([v for v in json.loads(x) if v is not None] or [np.nan]) for x in J.judge]); js = np.where(np.isfinite(js), js, np.nanmedian(js)); V = {"GreyBox": T.mean(1), "self-check": T[:, 0], "judge": js}
    if O is not None and (O.episode_id.values == d.episode_id.values).all(): V["another model answers"] = (ang(cn(O["counts" if "counts" in O else [c for c in O if "count" in c][0]])) * SG).mean(1)
    mem = {k: np.flatnonzero(cl == k) for k in us}; bt = [np.concatenate([mem[k] for k in rg.choice(us, len(us))]) for _ in range(1000)]; rp = lambda v, i: cor(resid(v[i], fl[i]), resid(p[i], fl[i])); al = np.arange(len(d)); o["calls, agreement with the probe inside family and label"] = {}
    for n, v in V.items(): b = [rp(v, i) for i in bt]; o["calls, agreement with the probe inside family and label"][n] = [f(rp(v, al)), f(np.percentile(b, 2.5)), f(np.percentile(b, 97.5))]
    good = np.zeros(len(d))                                                   # how often the probe orders this call right against the other class of its family
    for i in al: z = al[(fam == fam[i]) & (y != y[i])]; good[i] = np.mean((p[i] > p[z]) == (y[i] == 1)) if len(z) else np.nan
    md = np.nanmedian(good[good < 1]) if (good < 1).any() else 1; o["GreyBox AUC where the probe is right / wrong"] = [f(within_auroc(y[good >= .9], T.mean(1)[good >= .9], fam[good >= .9])), int((good >= .9).sum()), f(within_auroc(y[good < .9], T.mean(1)[good < .9], fam[good < .9])), int((good < .9).sum())]
    res[a] = o; print(a, json.dumps(o, indent=1), flush=True)
(R / "results/t1/checks/geometry_detection_link.json").write_text(json.dumps(res, indent=1)); print("LINK DONE")
