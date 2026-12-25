#!/usr/bin/env python
"""Two checks asked for by an outside review (exploratory; stored data, inputs already used; reported whatever they show).
part=pairs  the paper's "own part" (.064) is the partial correlation of a model's own answers with its own states, given the answers and states of the seven other models, five text embeddings and the pair of kinds.
            Here the same number for all 56 WRONG pairs: answers of a with states of b, given every other variable (the other seven answers, the other seven states, the text, the kinds). Rank of the true pairing among all 40,320.
part=inside inside one kind, six fixed depths: GreyBox (8 answers), embeddings of the input, embeddings of the replies, and the plain sum of the ranks of GreyBox and the best input embedding (one per depth, after the fact, which favours the text)
  -> results/t1/checks/wrong_pairs.json, results/t1/checks/inside_with_text.json"""
import sys, json
from pathlib import Path
P_ = Path(__file__).resolve().parent / "289_geometry_checks_exploratory.py"; part_ = dict(a.split("=") for a in sys.argv[1:])["part"]; src_ = P_.read_text().split('if part == "matrix":')[0]; __file__ = str(P_); exec(compile(src_, str(P_), "exec")); f4 = lambda x: round(float(x), 4)
def dk_(kind):
    i, j = iu(len(kind)); ks = np.unique(kind); c = np.searchsorted(ks, kind); _, G = np.unique(np.minimum(c[i], c[j]) * len(ks) + np.maximum(c[i], c[j]), return_inverse=True); nk = np.bincount(G); return lambda v: v - (np.bincount(G, v) / nk)[G]
def pmat(V): X = np.linalg.inv(V.T @ V); d = np.sqrt(np.diag(X)); return -X / np.outer(d, d)
def pairs(S):
    P, H, E, kind = load(S); dk = dk_(kind); A = [dk(rk(d8(P[m], 11 + i))) for i, m in enumerate(M)]; Hd = [dk(rk(dH(H[m][:, LAY[m]]))) for m in M]; X = np.zeros((n, n))
    com = [dk(rk(dH(E[e][M[0]]))) for e in ("minilm", "mpnet", "qemb06")]; rep = {m: [dk(rk(dH(E["r_" + e][m]))) for e in ("mpnet", "qemb06")] for m in M}
    for a, m in enumerate(M): X[a] = pmat(np.stack(A + Hd + com + rep[m], 1))[a, n:2 * n]          # the replies are those of the model that answers
    o = ~np.eye(n, dtype=bool); r = {"rows: answers of, columns: states of": M, "partial correlation": X.round(4).tolist(), "own": f4(np.diag(X).mean()), "wrong pairs": f4(X[o].mean()), "largest wrong pairs": sorted(X[o].round(4).tolist())[-5:], "rank of the true pairing among 40,320": perm_rank(X), "own is the largest of its row": int((X.argmax(1) == np.arange(n)).sum()), "own is the largest of its column": int((X.argmax(0) == np.arange(n)).sum())}; return S, r
def one(z):
    S, i = z; m = M[i]; P, H, E, kind = load(S); A = d8(P[m], 11 + i); em = {e: dH(E[e][m]) for e in E}; em = {e: v for e, v in em.items() if np.isfinite(v).all()}; ti = [e for e in em if not e.startswith("r_")]; tr = [e for e in em if e.startswith("r_")]; W = [np.where(kind == s)[0] for s in np.unique(kind)]; Ra, Rt = rk(A), {e: rk(em[e]) for e in ti}; N = len(kind)
    def sq(v): X = np.zeros((N, N)); X[iu(N)] = v; return X + X.T
    J = {e: sq(Ra + Rt[e]) for e in ti}; ins = lambda D, h, ix: float(np.mean([rho(rk(D[np.ix_(w, w)]), rk(h[np.ix_(w, w)])) for w in ix if len(w) > 3])); rg = np.random.default_rng([3400, i, S == "test"]); BX = [[np.unique(w[rg.integers(0, len(w), len(w))]) for w in W] for _ in range(100)]; o, B = [], []
    for j in range(H[m].shape[1]):
        h = dH(H[m][:, j]); I = {e: ins(em[e], h, W) for e in em}; b = max(ti, key=I.get); r = max(tr, key=I.get) if tr else None; D = [A, em[b], J[b]] + ([em[r]] if r else []); o.append([ins(x, h, W) for x in D] + ([] if r else [np.nan])); w = np.array([[ins(x, h, ix) for x in (A, em[b], J[b])] for ix in BX]); B.append(np.stack([w[:, 0] - w[:, 1], w[:, 2] - w[:, 0]]))
    return S, i, np.array(o), np.mean(B, 0)
from multiprocessing import get_context
def main():
    if part_ == "pairs":
        with get_context("fork").Pool(2) as Po: return dict(Po.map(pairs, ("test", "fresh")))
    with get_context("fork").Pool(16) as Po: O = Po.map(one, [(S, i) for S in ("test", "fresh") for i in range(n)], chunksize=1)
    r = {}
    for S in ("test", "fresh"):
        T = np.array([x[2] for x in O if x[0] == S]); B = np.mean([x[3] for x in O if x[0] == S], 0); r[S] = {k: {"mean": None if np.isnan(T[..., q]).any() else f4(T[..., q].mean()), "by model": {m: None if np.isnan(T[a, :, q]).any() else f4(T[a, :, q].mean()) for a, m in enumerate(M)}, "by depth": [None if np.isnan(v) else f4(v) for v in T[..., q].mean(0)]} for q, k in enumerate(("GreyBox", "input embedding, best", "GreyBox + input embedding", "reply embedding, best"))}
        r[S] |= {"draws left out because a value was undefined": int(np.isnan(B[0]).sum()), "GreyBox minus input embedding, 95% interval over inputs": [f4(v) for v in np.nanpercentile(B[0], [2.5, 97.5])], "sum minus GreyBox, 95% interval over inputs": [f4(v) for v in np.nanpercentile(B[1], [2.5, 97.5])]}
    return r
if __name__ == "__main__" or True: res = {"note": __doc__} | main(); (OUT / {"pairs": "wrong_pairs.json", "inside": "inside_with_text.json"}[part_]).write_text(json.dumps(res, indent=1)); [print(S, json.dumps(res[S])) for S in ("test", "fresh")]
