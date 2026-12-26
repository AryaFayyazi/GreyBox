#!/usr/bin/env python
"""Can eight questions be chosen for the model's OWN part of the geometry? (asked by an outside review, 2026-12-26). Exploratory; stored data; rules fixed before the first run.
Choice for a held-out model m: only the seven other models and development inputs. Greedy, one question at a time. Objective: mean over training models a of
  r(answers of a, own target of a) - mean over b != a of r(answers of a, own target of b);
  own target of a = ranked hidden distances of a, with the mean of every pair of kinds, the hidden distances of the six other training models and three text embeddings removed.
Test on m, test and fresh inputs, 8 sampled answers: partial correlation of m's reading with m's states, holding fixed the states of the seven other models, the SAME reading of the seven other models, three text embeddings, every pair of kinds.
  'wrong': the same with the states of another model (mean of seven), all other variables fixed.
Readings: own-chosen 8 and 16; shared-chosen 8 (script 355); random 8 and 16 (10 sets); all 88 with 8 answers and with 1 answer; embedded replies (eight replies; two embedders).
-> results/t1/checks/own_question_choice.json"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

_f, _DOC = __file__, __doc__.split("\n")[0]
sys.argv = ["x", "part=none"]
_p = Path(_f).resolve().parent / "355_question_banks.py"
exec(compile(_p.read_text().split("\nif __name__")[0], str(_p), "exec"))
BANK = json.loads((R / "results/t1/checks/question_banks_choose.json").read_text())
name = {str(q): i for i, q in enumerate(items)}
ND = 500


def unit(v):
    v = v - v.mean()
    return v / np.sqrt(v @ v)


def resid(y, X):
    Q, _ = np.linalg.qr(X)
    return y - Q @ (Q.T @ y)


def choose(m):
    o = [a for a in M if a != m]
    dk = dk_(DEV["kind"])
    Hd = {a: dk(ranks(DEV["H"][a])) for a in o}
    com = [dk(ranks(x)) for x in DEV["E"]]
    T = np.stack([unit(resid(Hd[a], np.stack([Hd[b] for b in o if b != a] + com, 1))) for a in o])     # [7, pairs]
    b, tr = [], []
    S = {a: np.zeros(T.shape[1], np.float32) for a in o}
    for _ in range(16):
        best = (-9, None)
        for q in range(88):
            if q in b:
                continue
            C = np.stack([T @ unit(dk(ranks(S[a] + DEV["Q"][a][:, q]))) for a in o])  # [answers of, target of]
            v = np.trace(C) / 7 - (C.sum() - np.trace(C)) / 42
            best = max(best, (v, q))
        b.append(best[1])
        tr.append(best[0])
        for a in o:
            S[a] = S[a] + DEV["Q"][a][:, b[-1]]
    return m, b, tr


def test(job):
    t, i, sets = job
    P, H, E, kind = load(t)
    dk = dk_(kind)
    Hd = [dk(rk(dH(H[a][:, LAY[a]]))) for a in M]
    com = [dk(rk(dH(E[e][M[0]]))) for e in ("minilm", "mpnet", "qemb06")]
    Ts, T1 = [sampled(P[a], 600 + z) for z, a in enumerate(M)], [g.theta_sampled(np.random.default_rng(800 + z).binomial(1, P[a]), 1) for z, a in enumerate(M)]
    out = {}

    def val(A):
        X = pmat(np.stack(A + Hd + com, 1))[i, 8:16]
        return [float(X[i]), float(np.delete(X, i).mean())]
    for k, b in sets.items():
        TT = T1 if k == "all 88, one answer" else Ts
        out[k] = val([dk(rk(g.sq_dist(x[:, b]))) for x in TT])
    for e in ("r_mpnet", "r_qemb06"):
        if all(np.isfinite(np.asarray(E[e][a])).all() for a in M):
            out["replies " + e[2:]] = val([dk(rk(dH(E[e][a]))) for a in M])
    return t, M[i], out


if __name__ == "__main__":
    ids = np.random.default_rng(362).choice(dev, ND, replace=False)
    iu_ = np.triu_indices(ND, 1)
    X_ = [np.load(g.L2 / "minilm.npy")] + [np.load(f"/tmp/claude-1006/s/741388786272/scratchpad/t5d/emb_{e}.npy") for e in ("mpnet", "qemb06")]
    DEV = {"kind": C.source.values.astype(str)[ids], "E": [dH(x[ids])[iu_] for x in X_], "H": {a: dH(g.hidden(a)[0][ids][:, LAY[a]])[iu_] for a in M}, "Q": {a: pairs_sq(sampled(g.p_yes(a)[0][ids], 500 + i)) for i, a in enumerate(M)}}
    with get_context("fork").Pool(8) as p:
        ch = {m: (b, tr) for m, b, tr in p.imap(choose, M)}
    rng = np.random.default_rng(3620)
    rnd = {z: [rng.choice(88, z, replace=False).tolist() for _ in range(10)] for z in (8, 16)}
    J = []
    for t in ("fresh", "test"):
        for i, m in enumerate(M):
            sets = {"own-chosen 8": ch[m][0][:8], "own-chosen 16": ch[m][0], "shared-chosen 8": [name[q] for q in BANK[m]["questions chosen by others"][:8]], "all 88": list(range(88)), "all 88, one answer": list(range(88))}
            sets.update({f"random {z} #{k}": b for z in rnd for k, b in enumerate(rnd[z][:10 if z == 8 else 4])})
            J.append((t, i, sets))
    with get_context("fork").Pool(8) as p:
        O_ = p.map(test, J, chunksize=1)
    res = {"note": _DOC, "chosen": {m: {"questions": [str(items[q]) for q in ch[m][0]], "objective on development inputs": [f4(v) for v in ch[m][1]]} for m in M}}
    for t in ("test", "fresh"):
        X = {m: o for s_, m, o in O_ if s_ == t}
        for m in X:
            for z in (8, 16):
                X[m][f"random {z}"] = np.mean([v for k, v in X[m].items() if k.startswith(f"random {z} #")], 0).tolist()
        ks = [k for k in X[M[0]] if "#" not in k]
        res[t] = {"mean [own, wrong]": {k: [f4(np.mean([X[m][k][j] for m in M])) for j in (0, 1)] for k in ks}, "by model, own": {k: {m: f4(X[m][k][0]) for m in M} for k in ks}}
    (R / "results/t1/checks/own_question_choice.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({t: res[t]["mean [own, wrong]"] for t in ("test", "fresh")}, indent=1))
    print({m: res["chosen"][m]["questions"][:8] for m in M})
