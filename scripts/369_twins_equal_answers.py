"""G86 (247 pairs, open agents) and G103 (123 pairs, Claude): GreyBox cut to 8 and to 4 answers per call; the self-check has 4. Exploratory, stored answers.
-> results/t1/checks/twins_equal_answers.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd  # noqa: E401
R = Path(__file__).resolve().parents[1]; O = Path("/data/models/graybox_ws/outputs"); rg = np.random.default_rng(369); sg = np.array([-1, 1, 1, 1, 1, 1, 1, 1.]); f4 = lambda x: round(float(x), 4)  # noqa: E731
ang = lambda k, m: 2 * np.arcsin(np.sqrt((k + 3 / 8) / (m + 3 / 4)))  # noqa: E731
win = lambda d: np.where(np.abs(d) < 1e-9, .5, (d > 0) * 1.)  # noqa: E731


def few(A, B, n, draws=400):
    w = np.zeros(len(A))
    for _ in range(draws):
        x, y = [np.where(C[..., 1] > 0, ang((rg.random(C.shape[:2]) < C[..., 0] / np.maximum(C[..., 1], 1)) * 1., 1), np.pi / 2) for C in (A, B)]; d = (x - y) * sg
        if n < 8: d = np.take_along_axis(d, rg.permuted(np.tile(np.arange(8), (len(A), 1)), axis=1)[:, :n], 1)
        w += win(d.mean(1))
    return w / draws


def score(A, B, sc):
    d = (ang(A[..., 0], A[..., 1]) - ang(B[..., 0], B[..., 1])) * sg
    return dict(sc=sc, w={"GreyBox 32": win(d.mean(1)), "GreyBox 8": few(A, B, 8), "GreyBox 4": few(A, B, 4), "self-check 4": win(d[:, 0])})


def table(groups):
    def ci(f):
        o, e = np.zeros(4000), []
        for g in groups:
            v = f(g["w"]); e.append(v.mean()); m = [np.flatnonzero(g["sc"] == q) for q in np.unique(g["sc"])]; S, N = np.array([v[i].sum() for i in m]), np.array([len(i) for i in m]); r = rg.integers(len(m), size=(4000, len(m))); o += S[r].sum(1) / N[r].sum(1) / len(groups)
        return [f4(np.mean(e)), *[f4(q) for q in np.percentile(o, [2.5, 97.5])]]
    out = {k: ci(lambda w: w[k]) for k in groups[0]["w"]}
    out.update({f"{k} minus self-check 4": ci(lambda w: w[k] - w["self-check 4"]) for k in ("GreyBox 32", "GreyBox 8", "GreyBox 4")}); out["pairs"] = [len(g["sc"]) for g in groups]; out["self-check ties"] = [int((g["w"]["self-check 4"] == .5).sum()) for g in groups]
    return out


gs = []
for a in ("gemma4", "gptoss20b"):
    b = pd.read_parquet(O / f"g86/{a}_reads.parquet"); b = b[b.seen.astype(bool)]; V, W = b[b.y == 1].set_index("pair"), b[b.y == 0].set_index("pair"); ix = [p for p in V.index if p in W.index]
    gs.append(score(*[np.array([json.loads(D.counts[p]) for p in ix], float) for D in (V, W)], V.scenario_id[ix].astype(str).values))
X = [json.loads(x) for x in open(O / "g103/reads.jsonl")]
cl = score(*[np.array([r[k] for r in X], float) for k in ("violating", "allowed")], np.array([r["pid"].rsplit(".", 1)[0] for r in X]))
out = {"G86, two open agents": table(gs), "G103, Claude Haiku 5.5": table([cl])}
(R / "results/t1/checks/twins_equal_answers.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
