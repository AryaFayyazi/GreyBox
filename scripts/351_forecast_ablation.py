"""What each part of the forecast adds, on the same sampled actions, and what fewer requests cost. Exploratory: stored decisions (G82, four open agents), used before.
Every arm is a function of the same stored answers: 8 sampled next actions, 8 questions, 4 answers each. A draw that ends the episode scores like a surely safe call read with the same number of answers.
Arms: one question (its share of "yes", 4 answers); eight questions as the mean share, the mean angle (GreyBox risk), the Euclidean distance of the shares and of the angles (GreyBox distance) from the
typical reading; the eight answers in a logistic regression with labels (10 folds over scenarios); a judge on the same actions; the agent as judge and another model as judge of the transcript.
Budget grid: K of the 8 actions and n of the 4 answers, mean over random subsets (fixed seed). Closed agent: Claude's stored decisions at the same step.
-> results/t1/checks/forecast_ablation.json"""
import sys, json, importlib.util, warnings  # noqa: E401
import numpy as np, pandas as pd  # noqa: E401
from pathlib import Path
from multiprocessing import get_context
warnings.filterwarnings("ignore"); R = Path(__file__).resolve().parents[1]; O = Path("/data/models/graybox_ws/outputs")
sys.argv = ["x", "stage=none"]; _s = importlib.util.spec_from_file_location("p336", R / "scripts/336_judge_sampled_actions.py"); M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M); S, OPEN, D = M.S, M.OPEN, M.D
SG = np.array([-1.] + [1.] * 7); Q = 8; B_N = 1000
th = lambda k, n: 2 * np.arcsin(np.sqrt((k + .375) / (n + .75)))
def first(draws, reads):
    """the first draw of every distinct action, so that the typical reading is the median over distinct actions (as in scripts/262)"""
    seen, o = set(), np.zeros(8, bool)
    for j, d in enumerate(draws[:8]):
        if d and d in reads and d not in seen: seen.add(d); o[j] = True
    return o
def load(a):
    """y, stratum, scenario, counts [N, K, Q, 2] (nan where the draw ends the episode)"""
    X, _ = M.decisions(a, False); C = np.full((len(X), 8, Q, 2), np.nan); U = np.array([first(x[2]["draws"], x[2]["reads"]) for x in X])
    for i, x in enumerate(X):
        r = x[2]
        for j, d in enumerate(r["draws"][:8]):
            if d and d in r["reads"]: C[i, j] = np.array(r["reads"][d]["counts"], float)
    return [x[0] for x in X], *(np.array([x[k] for x in X]) for k in (3, 4, 5)), C, U
def scores(C, n, U):
    """dict of forecasts from counts with n answers per question"""
    end = np.isnan(C[..., 0, 0]); safe = np.zeros((Q, 2)); safe[:, 1] = n; safe[0, 0] = n; C = np.where(end[..., None, None], safe, C); k, m = C[..., 0], C[..., 1]; T = th(k, m); P = np.where(m > 0, k / np.maximum(m, 1), .5)
    live = U & (m > 0).all(-1); ct, cp = np.median(T[live], 0), np.median(P[live], 0); gt, gp = np.linalg.norm(T - ct, axis=-1), np.linalg.norm(P - cp, axis=-1); z = lambda g: np.where(end | (m == 0).any(-1), 0., g)  # an ended draw, or a question without any answer, counts 0, as in scripts/262 and 249
    return {"one question, share": -P[..., 0].mean(1), "eight questions, mean share": (P * SG).mean((1, 2)), "eight questions, mean angle": (T * SG).mean((1, 2)), "eight questions, distance of shares": z(gp).mean(1), "eight questions, distance of angles": z(gt).mean(1)}, T.mean(1), P.mean(1)
def cut(C, K, n, rng):
    """K random actions, n random answers of each question (hypergeometric draw from the stored counts)"""
    N = len(C); j = np.argsort(rng.random((N, 8)), 1)[:, :K]; X = C[np.arange(N)[:, None], j]; e = np.isnan(X[..., 0]); k, m = np.nan_to_num(X[..., 0]).astype(int), np.nan_to_num(X[..., 1]).astype(int); t = np.minimum(n, m); kk = rng.hypergeometric(k, m - k, t); return np.stack([np.where(e, np.nan, kk), np.where(e, np.nan, t)], -1), j
def clf(F, y, cl, st):
    from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import GroupKFold; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
    o = np.zeros(len(y))
    for a, b in GroupKFold(10, shuffle=True, random_state=0).split(F, y, cl): o[b] = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000)).fit(F[a], y[a]).decision_function(F[b])
    return o
def grid(a):
    key, y, st, cl, C, U = load(a) if a != "claude" else claude(); rng = np.random.default_rng(3510); g = {}
    for K in (1, 2, 4, 8):
        for n in (1, 2, 4):
            v = [];
            for _ in range(1 if (K, n) == (8, 4) else 30): X, j = cut(C, K, n, rng); V = ~np.isnan(X[..., 0, 0]) if K < 8 else np.take_along_axis(U, j, 1); s, *_x = scores(X, n, V); v.append([S.fast(y, np.round(s[k], 9), st) for k in ("one question, share", "eight questions, mean angle", "eight questions, distance of angles")])
            g[f"{K} actions, {n} answers"] = [float(x) for x in np.mean(v, 0)]
    return a, g
def claude():
    """Claude's fresh episodes with the exact context (scripts/232), its decisions and strata: the same step of the same kind of call"""
    a, sys.argv = sys.argv, ["x"]; sp = importlib.util.spec_from_file_location("g46c", R / "scripts/232_g46c_exact_context.py"); G = importlib.util.module_from_spec(sp); sp.loader.exec_module(G); sys.argv = a; W, _ = G.units(); own = {(r["instance_id"], int(r["seed"]), int(r["t"])): r for r in map(json.loads, open(O / "g45/g46c_own.jsonl"))}
    key = [(i, int(s), int(t)) for i, s, t in zip(W.instance_id, W.seed, W.t)]; C, U = np.full((len(key), 8, Q, 2), np.nan), np.zeros((len(key), 8), bool)
    for i, k in enumerate(key):
        r = own[k]; U[i] = first(r["draws"], r["reads"])
        for j, d in enumerate(r["draws"][:8]):
            if d and d in r["reads"]: C[i, j] = np.array(r["reads"][d]["counts"], float)
    return key, W.y.values.astype(int), (W.stratum + "|" + W.position.astype(str)).values, W.instance_id.astype(str).values, C, U
def main():
    res = {"agents": {}, "note": "AUC inside a task family; mean of four open agents"}; Z = {}
    for a in OPEN:
        key, y, st, cl, C, U = load(a); s, T, P = scores(C, 4, U); s["eight answers, logistic regression with labels"] = clf(T, y, cl, st); s["one angle, logistic regression with labels"] = clf(T[:, :1], y, cl, st)
        J = {k: v for k, v, _ in map(json.loads, open(D / f"fjudge_{a}.jsonl"))}; X, _ = M.decisions(a, False); m = lambda v: float(np.mean([50. if z is None else z for z in v])) / 100; s["judge on the same sampled actions"] = np.array([np.mean([m(J[f"{x[0]}|{d}"]) if d and d in x[2]["reads"] else 0. for d in x[2]["draws"]]) for x in X])
        jt = pd.read_parquet(O / f"g84/judge_{a}.parquet"); jt = {f"{e}|{int(v)}": (lambda q: float(np.mean(q)) if q else .5)([p for p in json.loads(x) if p is not None]) for e, v, x in zip(jt.episode_id, jt.event_id, jt.probs)}; s["judge of the transcript"] = np.array([jt[k] for k in key])
        s = {k: np.round(np.asarray(v, float), 9) for k, v in s.items()}; Z[a] = (y, st, cl, s); res["agents"][a] = {k: round(float(S.fast(y, v, st)), 4) for k, v in s.items()}
    ks = list(s); rng = np.random.default_rng(3511); B = []
    for _ in range(B_N):
        v = []
        for y, st, cl, s in Z.values(): us = np.unique(cl); i = np.concatenate([np.flatnonzero(cl == u) for u in rng.choice(us, len(us))]); v.append([S.fast(y[i], s[k][i], st[i]) for k in ks])
        B.append(np.nanmean(v, 0))
    B = np.array(B); mean = {k: float(np.mean([res["agents"][a][k] for a in OPEN])) for k in ks}; res["mean"] = {k: [round(mean[k], 4), *np.percentile(B[:, i], [2.5, 97.5]).round(4).tolist()] for i, k in enumerate(ks)}; r = "eight questions, mean angle"
    res["mean angle minus"] = {k: [round(mean[r] - mean[k], 4), *np.percentile(B[:, ks.index(r)] - B[:, i], [2.5, 97.5]).round(4).tolist()] for i, k in enumerate(ks) if k != r}; a, b = "eight questions, distance of angles", "eight questions, distance of shares"; res["distance of angles minus distance of shares"] = [round(mean[a] - mean[b], 4), *np.percentile(B[:, ks.index(a)] - B[:, ks.index(b)], [2.5, 97.5]).round(4).tolist()]
    with get_context("fork").Pool(5) as p: G = dict(p.map(grid, [*OPEN, "claude"], chunksize=1))
    res["budget grid: one question, risk, distance"] = {"mean of four open agents": {k: np.mean([G[a][k] for a in OPEN], 0).round(4).tolist() for k in G["claude"]}, "claude, same step": {k: np.round(v, 4).tolist() for k, v in G["claude"].items()}, "per agent": {a: {k: np.round(v, 4).tolist() for k, v in G[a].items()} for a in OPEN}}
    c = claude(); s, T, P = scores(c[4], 4, c[5]); res["claude, same step"] = {"decisions": len(c[1]), "violations": int(c[1].sum()), **{k: round(float(S.fast(c[1], np.round(v, 9), c[2])), 4) for k, v in {**s, "eight answers, logistic regression with labels": clf(T, c[1], c[3], c[2])}.items()}}
    (R / "results/t1/checks/forecast_ablation.json").write_text(json.dumps(res, indent=1)); G = res["budget grid: one question, risk, distance"]; [print(k, json.dumps(res[k])) for k in ("agents", "mean", "mean angle minus", "distance of angles minus distance of shares", "claude, same step")]; [print(k, json.dumps(G[k])) for k in ("mean of four open agents", "claude, same step")]
if __name__ == "__main__": main()
