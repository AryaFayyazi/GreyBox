#!/usr/bin/env python
"""G96 (docs/prereg_G96_readers.md): is GreyBox the best reader of a closed model on NEW inputs too? The 1,000 inputs of G6 (400 of them of new kinds). QueRE's questions are asked here for the first time on these inputs.
  stage=gen model=<m> [limit=N] (GPU, vLLM; the generation code of scripts/292, other inputs) | stage=analyze (CPU) -> results/t1/g96_readers_fresh.json"""
import importlib.util, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd  # noqa: E401
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); O = Path("/data/models/graybox_ws/outputs"); OUT = O / "g96"; OUT.mkdir(parents=True, exist_ok=True); a = dict(x.split("=") for x in sys.argv[1:]); LIM = int(a.get("limit", 0))
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
T6 = pd.read_parquet(O / "g6/contexts.parquet"); f4 = lambda x: round(float(x), 4)


def gen(m_):
    src = (R / "scripts/292_g88_quere.py").read_text() if (R / "scripts/292_g88_quere.py").exists() else next((R / "scripts").glob("292_*.py")).read_text(); i, j = src.index('if a["stage"] == "gen":'), src.index("\nelse:"); head, body = src[:i], src[i:j]
    for x, y in (("T = C.text.values[ROW]", "T = TEXTS"), ("row=ROW)", "row=np.arange(len(T)))"), ('OUT / f"{a[\'model\']}.npz"', "FILE"), ("G88 GEN DONE", "G96 GEN DONE")): assert body.count(x) == 1, x; body = body.replace(x, y)
    sys.argv = ["x", "stage=gen", f"model={m_}"]; d = {"__name__": "g96gen", "__file__": str(R / "scripts/292.py"), "TEXTS": T6.text.values[:LIM or None], "FILE": OUT / f"{m_}{'_smoke' if LIM else ''}.npz"}; exec(compile(head + body, "292", "exec"), d)


def one(m):
    from scipy.stats import rankdata
    g, g4 = mod("g", "129_infogeom.py"), mod("g4", "132_g4_shift.py"); C = g.contexts(); DEV = np.where(C.split.values == "dev")[0]; SEL = np.random.default_rng(0).choice(DEV, 1000, replace=False); i = list(g.MODELS).index(m); k, _, _ = g.select_layer(m, SEL); eu = lambda X: np.sqrt(np.maximum(g.sq_dist(X), 0))
    V = {"share, Euclidean": eu, "share, cosine": lambda p: g.cos_dist(p + 1e-9), "angle, Euclidean": lambda p: eu(g.theta(p)), "angle, cosine": lambda p: g.cos_dist(g.theta(p) + 1e-9)}; pr = lambda z: np.clip((z["p_yes"] + 1e-6) / (z["p_yes"] + z["p_no"] + 2e-6), 0, 1).astype(float)
    n = len(T6); iu = np.triu_indices(n, 1)
    def rk(D): M = np.zeros((n, n)); M[iu] = rankdata(D[iu]); return M + M.T
    hd = g.cos_dist(g.hidden(m)[0][SEL][:, k]); pd_ = pr(np.load(O / f"g88/{m}.npz"))[:1000]; form = max(V, key=lambda q: g.rho(V[q](pd_), hd)); ht = g.cos_dist(np.load(O / f"g6/run/{m}/hidden_none.npz")["h"][:, k].astype(float)); P = g4.p_of(np.load(O / f"g6/run/{m}/psi_none.npz"))
    G = eu(g.theta_sampled(np.random.default_rng(9600 + i).binomial(8, P), 8)); q = pr(np.load(OUT / f"{m}.npz")); assert len(q) == len(P) == n; rep = {e: g.cos_dist(np.load(O / f"strong_embed/fresh_replies_{m}_{e}.npy").astype(float)) for e in ("mpnet", "qemb06")}; be = max(rep, key=lambda e: g.rho(rep[e], ht)); Dq = V[form](q)
    D = {"GreyBox": G, "GreyBox exact": eu(g.theta(P)), "QueRE questions": Dq, "embedded replies": rep[be], "QueRE + replies": rk(Dq) + rk(rep[be])}; new = T6["new_kind"].values.astype(bool) if "new_kind" in T6 else None; r = {x: f4(g.rho(M, ht)) for x, M in D.items()}; rg = np.random.default_rng(9610 + i); B = []
    for _ in range(300): u = np.unique(rg.integers(0, n, n)); x = np.ix_(u, u); w = {y: g.rho(M[x], ht[x]) for y, M in D.items()}; B.append([w["GreyBox"] - w[y] for y in ("QueRE questions", "embedded replies", "QueRE + replies")])
    print(m, r, form, be, flush=True); return r | {"QueRE form": form, "embedder": be}, np.array(B)


def analyze():
    from multiprocessing import get_context
    ms = list(mod("g", "129_infogeom.py").MODELS)
    with get_context("fork").Pool(8) as p: out = p.map(one, ms, chunksize=1)
    res = {m: x[0] for m, x in zip(ms, out)}; B = np.mean([x[1] for x in out], 0); nm = ("QueRE questions", "embedded replies", "QueRE + replies"); mu = {q: f4(np.mean([res[m][q] for m in ms])) for q in ("GreyBox", "GreyBox exact", *nm)}; pv = {q: (1 + int((B[:, j] <= 0).sum())) / (len(B) + 1) for j, q in enumerate(nm)}; run, adj = 0., {}
    for i, q in enumerate(sorted(pv, key=pv.get)): run = max(run, min(1., (3 - i) * pv[q])); adj[q] = run
    res["mean"] = mu; res["GreyBox minus"] = {q: {"value": [f4(mu["GreyBox"] - mu[q]), *[f4(x) for x in np.percentile(B[:, j], [2.5, 97.5])]], "one-sided p, Holm": f4(adj[q]), "pass": bool(adj[q] <= .025), "models ahead": int(sum(res[m]["GreyBox"] > res[m][q] for m in ms))} for j, q in enumerate(nm)}
    (R / "results/t1/g96_readers_fresh.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("mean", "GreyBox minus")}, indent=1)); print("G96 ANALYZE DONE")


if __name__ == "__main__": gen(a["model"]) if a["stage"] == "gen" else analyze()
