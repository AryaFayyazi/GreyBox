#!/usr/bin/env python
"""What makes a set of questions good? (after an outside review, 2026-12-26). Exploratory: stored answers and states of the eight open models. The rules below were fixed before the first run.
Recovery = Spearman correlation of GreyBox distances (8 sampled answers per question) with the true hidden distances at the layer of the main text.
part=random   300 random sets for each size. Two properties that need no weights, from the model's own answers to development inputs: diversity = effective rank of the angles, (sum of eigenvalues)^2 / sum of squares of their covariance;
              spread = mean variance of the angles. Rank correlation of each property with recovery at fixed size, for every model.
part=choose   sets of 8, 16 and 32 questions, chosen on development inputs only, scored on the test inputs and on the fresh inputs:
              random (mean of 50 sets) | redundant (one question and its nearest ones in answers) | diverse (greedy, largest log determinant of the angle covariance; the model's own answers) |
              own (greedy, best copy of the model's own 88-question distances; own answers) | others (greedy, best recovery of the hidden distances of the seven OTHER models from their own answers; so it can be used for a closed model)
part=own      the own part of a model (partial correlation of scripts/340: all other answers, states and texts held fixed) with fewer questions and fewer answers, own pairs and wrong pairs
-> results/t1/checks/question_banks_<part>.json"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

P_ = Path(__file__).resolve().parent / "340_wrong_pairs_and_input_text.py"
_a = dict(a.split("=") for a in sys.argv[1:])
PART, sys.argv = _a["part"], ["x", "part=none"]
src = P_.read_text().split("\nif __name__")[0]
_f = __file__
__file__ = str(P_)
exec(compile(src, str(P_), "exec"))                     # load(), rk(), d8(), dH(), pmat(), M, LAY, sel, C, g ...
__file__ = _f
SIZES = (4, 8, 16, 32, 64)
TH = {}                                                 # sampled angles
sq = lambda T: ((T[:, None] - T[None]) ** 2)            # noqa: E731   [N, N, Q]


def sampled(P, seed):
    return g.theta_sampled(np.random.default_rng(seed).binomial(8, P), 8)


def setup():
    """per model: development angles and hidden distances (400 inputs), test and fresh inputs"""
    D = {}
    A = load("test")
    F = load("fresh")
    ids = np.random.default_rng(355).choice(dev, 400, replace=False)
    for i, m in enumerate(M):
        p, _ = g.p_yes(m)
        D[m] = {"dev": (sampled(p[ids], 500 + i), g.hidden(m)[0][ids][:, LAY[m]]), "test": (sampled(A[0][m], 600 + i), A[1][m][:, LAY[m]]), "fresh": (sampled(F[0][m], 700 + i), F[1][m][:, LAY[m]])}
    return D


def pairs_sq(T):
    i, j = np.triu_indices(len(T), 1)
    return ((T[i] - T[j]) ** 2).astype(np.float32)      # [pairs, Q]


def ranks(v):
    v = rankdata(v)
    return (v - v.mean()) / v.std()


def eff(T):
    w = np.linalg.eigvalsh(np.cov(T.T))
    return float(w.sum() ** 2 / (w ** 2).sum())


def random_part(m):
    from scipy.stats import spearmanr
    T, H = DATA[m]["dev"]
    t, h = DATA[m]["test"]
    k = np.random.default_rng(1).choice(len(t), 500, replace=False)
    S2, y, rng, out = pairs_sq(t[k]), ranks(dH(h[k])[np.triu_indices(500, 1)]), np.random.default_rng(3551), {}
    for z in SIZES:
        B = [rng.choice(88, z, replace=False) for _ in range(300)]
        r = np.array([rho(ranks(S2[:, b].sum(1)), y) for b in B])
        a, v = np.array([eff(T[:, b]) for b in B]), np.array([T[:, b].var(0).mean() for b in B])
        out[z] = {"recovery, mean and 5-95%": [f4(x) for x in (r.mean(), *np.percentile(r, [5, 95]))], "diversity": f4(a.mean()), "diversity vs recovery": f4(spearmanr(a, r)[0]), "spread vs recovery": f4(spearmanr(v, r)[0]),
                  "recovery, least diverse and most diverse fifth": [f4(r[a <= np.quantile(a, .2)].mean()), f4(r[a >= np.quantile(a, .8)].mean())]}
    out["all 88: diversity on development inputs, recovery on all test inputs"] = [f4(eff(T)), f4(rho(rk(np.sqrt(np.maximum(g.sq_dist(t), 0))), rk(dH(h))))]
    return m, out


def greedy(X, Y, n):
    """X: list of [pairs, Q] squared differences, Y: list of standardised rank targets; adds the question with the best mean rank correlation"""
    S, cur = [], [np.zeros(len(x), np.float32) for x in X]
    for _ in range(n):
        best = max((float(np.mean([rho(ranks(c + x[:, q]), y) for c, x, y in zip(cur, X, Y)])), q) for q in range(X[0].shape[1]) if q not in S)
        S.append(best[1])
        cur = [c + x[:, S[-1]] for c, x in zip(cur, X)]
    return S


def diverse(T, n):
    K, S = np.cov(T.T) + 1e-3 * np.eye(T.shape[1]), []
    for _ in range(n):
        S.append(max((np.linalg.slogdet(K[np.ix_(S + [q], S + [q])])[1], q) for q in range(len(K)) if q not in S)[1])
    return S


def choose_part(m):
    i160 = np.random.default_rng(2).choice(400, 160, replace=False)
    small = {a: (DATA[a]["dev"][0][i160], DATA[a]["dev"][1][i160]) for a in M}
    X = {a: pairs_sq(small[a][0]) for a in M}
    T = DATA[m]["dev"][0]
    o = [a for a in M if a != m]
    iu160 = np.triu_indices(160, 1)
    S = {"diverse": diverse(T, 32), "own": greedy([X[m]], [ranks(X[m].sum(1))], 32), "others": greedy([X[a] for a in o], [ranks(dH(small[a][1])[iu160]) for a in o], 32)}
    c = np.nan_to_num(np.corrcoef(T.T))
    rng, out = np.random.default_rng(3552), {"questions chosen by others": [str(items[q]) for q in S["others"][:16]]}
    for t in ("test", "fresh"):
        A, H = DATA[m][t]
        y = rk(dH(H))
        score = lambda b: rho(rk(g.sq_dist(A[:, list(b)])), y)  # noqa: E731
        out[t] = {"all 88": f4(score(range(88)))}
        for z in (8, 16, 32):
            out[t][z] = {**{k: f4(score(v[:z])) for k, v in S.items()}, "random": f4(np.mean([score(rng.choice(88, z, replace=False)) for _ in range(50)])),
                         "redundant": f4(np.mean([score(np.argsort(-np.abs(c[q]))[:z]) for q in rng.choice(88, 10, replace=False)]))}
    return m, out


def own_part(job):
    """own part and wrong pairs for q questions and N answers (mean of three draws of questions)"""
    S_, q, N = job
    Pb, H, E, kind = load(S_)
    dk = dk_(kind)
    Hd = [dk(rk(dH(H[m][:, LAY[m]]))) for m in M]
    com = [dk(rk(dH(E[e][M[0]]))) for e in ("minilm", "mpnet", "qemb06")]
    rep = {m: [dk(rk(dH(E["r_" + e][m]))) for e in ("mpnet", "qemb06")] for m in M}
    R_ = []
    for s in range(1 if q == 88 else 3):
        b = np.random.default_rng(900 + s).choice(88, q, replace=False)
        A = [dk(rk(dA(Pb[m][:, b]) if N == 0 else np.sqrt(g.sq_dist(g.theta_sampled(np.random.default_rng(11 + i + 100 * s).binomial(N, Pb[m][:, b]), N))))) for i, m in enumerate(M)]
        X = np.stack([pmat(np.stack(A + Hd + com + rep[m], 1))[a, n:2 * n] for a, m in enumerate(M)])
        R_.append((np.diag(X).mean(), X[~np.eye(n, dtype=bool)].mean(), perm_rank(X)))
    v = np.mean(R_, 0)
    return f"{S_}, {q} questions, {'exact' if N == 0 else N} answers", {"own": f4(v[0]), "wrong pairs": f4(v[1]), "rank of the true pairing (mean)": f4(v[2])}


if __name__ == "__main__":
    if PART in ("random", "choose"):
        DATA = setup()
        with get_context("fork").Pool(8) as p:
            out = dict(p.imap(random_part if PART == "random" else choose_part, M))
        if PART == "random":
            out["mean"] = {z: {k: np.mean([out[m][z][k] for m in M], 0).round(4).tolist() for k in out[M[0]][z]} for z in SIZES}
            a = np.array([out[m]["all 88: diversity on development inputs, recovery on all test inputs"] for m in M])
            from scipy.stats import spearmanr
            out["eight models: diversity of all 88 against recovery"] = [f4(x) for x in spearmanr(a[:, 0], a[:, 1])]
        else:
            out["mean"] = {t: {"all 88": f4(np.mean([out[m][t]["all 88"] for m in M])), **{z: {k: f4(np.mean([out[m][t][z][k] for m in M])) for k in out[M[0]][t][z]} for z in (8, 16, 32)}} for t in ("test", "fresh")}
    else:
        J = [(s, q, N) for s in ("test", "fresh") for q, N in ((22, 8), (44, 8), (88, 2), (88, 8), (88, 32), (88, 0))]
        with get_context("fork").Pool(4) as p:
            out = dict(p.imap(own_part, J))
    (R / f"results/t1/checks/question_banks_{PART}.json").write_text(json.dumps({"note": "exploratory; stored data", **out}, indent=1))
    print(json.dumps(out.get("mean", out), indent=1))
    if PART == "random":
        print({m: out[m]["all 88: diversity on development inputs, recovery on all test inputs"] for m in M}, out["eight models: diversity of all 88 against recovery"])
        print({m: [out[m][z]["diversity vs recovery"] for z in SIZES] for m in M})
