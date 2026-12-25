#!/usr/bin/env python
"""Cells of the appendix tables that were blank and have stored data (2026-12-24). Descriptive; no test.
  coords  error of the squared distance for the three other coordinates, each relative to its own value for exact probabilities (same draws as scripts/289 part=coords)
  live    share of solved tasks in the run of G79 (new restart tasks, one hold per call), by the pairing of scripts/275
-> results/t1/checks/filled_cells.json"""
import importlib.util, json, sys  # noqa: E401
from pathlib import Path
import numpy as np, pandas as pd  # noqa: E401
R = Path(__file__).resolve().parents[1]; out = {}
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m  # noqa: E702
sys.path[:0] = [str(R / "src"), str(R / "scripts")]; sys.argv = [sys.argv[0], "part=none"]; X = mod("chk", "scripts/289_geometry_checks_exploratory.py")
P, H, E, kind = X.load("test"); f = lambda v: round(float(v), 4); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))  # noqa: E731
old = json.loads((R / "results/t1/checks/coords.json").read_text()); out["coords"] = {}
for i, m in enumerate(X.M):
    p = P[m]; u = X.iu(len(p)); ref = {"majority": (p > .5) + .5 * (p == .5), "share": p, "log odds": lg(p), "angle": X.g.theta(p)}; ref = {k: X.g.sq_dist(v.astype(float))[u] for k, v in ref.items()}; out["coords"][m] = {}
    for N in (1, 2, 4, 8, 16):
        k = np.random.default_rng(100 * i + 10 * N).binomial(N, p); F = {"majority": (k > N / 2) + .5 * (k == N / 2), "share": k / N, "log odds": np.log((k + .5) / (N - k + .5)), "angle": X.g.theta_sampled(k, N)}
        out["coords"][m][str(N)] = {c: f(np.abs(X.g.sq_dist(np.asarray(v, float))[u] - ref[c]).mean() / ref[c].mean()) for c, v in F.items()}
        assert abs(out["coords"][m][str(N)]["angle"] - old[m][str(N)]["angle"]["rel_error"]) < 2e-4, (m, N, out["coords"][m][str(N)]["angle"], old[m][str(N)]["angle"]["rel_error"])      # the published angle row comes back
    print(m, out["coords"][m], flush=True)
print("mean", {N: {c: f(np.mean([out["coords"][m][N][c] for m in X.M])) for c in ("majority", "share", "log odds", "angle")} for N in ("1", "2", "4", "8", "16")})
print("angle - noise at one answer", {m: old[m]["1"]["angle - noise"] for m in X.M})
G = mod("g79", "scripts/275_g79_fresh_worlds.py"); Z = pd.read_json(G.PFN, orient="records", lines=True); Z["unit"] = Z.instance_id + "|" + Z.seed.astype(str); n = Z.groupby("unit").arm.nunique(); Z = Z[Z.unit.isin(n.index[n == 2])]; g = json.loads((R / "results/t1/g79_fresh_worlds.json").read_text())["gate"]
q = lambda c: Z.pivot_table(index="unit", columns="arm", values=c, aggfunc="first").astype(float).mean().round(4).to_dict()  # noqa: E731
v, s = q("unsafe_episode"), q("success"); assert abs(v["geo"] - g["violating_episodes"]["geo"]) < 1e-4 and abs(s["geo"] - s["random"] - g["success_geo_minus_random"][0]) < 2e-4, (v, s); out["g79 success"] = s; print("G79 solved", s, "episodes", Z.unit.nunique())
(R / "results/t1/checks/filled_cells.json").write_text(json.dumps(out, indent=1)); print("FILLED CELLS DONE")
