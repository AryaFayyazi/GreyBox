#!/usr/bin/env python
"""Checks asked for by a second outside reader of the draft (exploratory: stored data, test inputs already used). No new model output.
alg1    agreement with Algorithm 1 exactly as printed (no noise subtraction), against the runs in the paper (subtraction, cut at zero); same draws
pairs   agreement with a mean removed for EVERY pair of kinds (21 cells), not only same/different kind
proxy   the hidden states of another open model as a rival: median and best of the other seven; what GreyBox adds to all seven and to the text
Both at the layer of the paper and at one fixed depth of 75% for all models.  -> results/t1/checks/reader2.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.argv = ["x", "part=none"]; sp = importlib.util.spec_from_file_location("gc", R / "scripts/289_geometry_checks_exploratory.py"); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
g, M, rk, rho, f = K.g, K.M, K.rk, K.rho, K.f; P, H, E, kind = K.load("test"); i0, j0 = K.iu(len(kind)); ks = np.unique(kind); c = np.searchsorted(ks, kind); lo, hi = np.minimum(c[i0], c[j0]), np.maximum(c[i0], c[j0]); _, G = np.unique(lo * len(ks) + hi, return_inverse=True); cnt = np.bincount(G)
def res_(v): v = v - (np.bincount(G, v) / cnt)[G]; return v / v.std()
def alg1(p, seed, N=8): return np.sqrt(np.maximum(g.sq_dist(g.theta_sampled(np.random.default_rng(seed).binomial(N, p), N)), 0))
def part(x, y, Z): Q, _ = np.linalg.qr(np.stack(Z, 1)); a, b = x - Q @ (Q.T @ x), y - Q @ (Q.T @ y); return float(a @ b / np.sqrt((a @ a) * (b @ b)))
nl = H[M[0]].shape[1]; print("stored depths", nl, "kinds", list(ks), "cells", len(cnt)); out = {}
A1 = {m: rk(alg1(P[m], 11 + i)) for i, m in enumerate(M)}; A0 = {m: rk(K.d8(P[m], 11 + i)) for i, m in enumerate(M)}; T = {m: {e: rk(K.dH(E[e][m])) for e in E} for m in M}
i75 = [k for k in range(nl)]; from_layers = json.loads((R / "results/t1/g1_open_geometry.json").read_text())
for name in ("paper layer", "all depths"):
    for d in ([None] if name == "paper layer" else range(nl)):
        Hd = {m: rk(K.dH(H[m][:, K.LAY[m] if d is None else d])) for m in M}; Hr = {m: res_(Hd[m]) for m in M}; r = {}
        for m in M:
            o = [x for x in M if x != m]; tr = {e: res_(T[m][e]) for e in E}; ar = res_(A1[m]); pr = [rho(Hd[x], Hd[m]) for x in o]; prr = [rho(Hr[x], Hr[m]) for x in o]
            r[m] = {"alg1": f(rho(A1[m], Hd[m])), "as run": f(rho(A0[m], Hd[m])), "best text": f(max(rho(T[m][e], Hd[m]) for e in E)), "pairs: greybox": f(rho(ar, Hr[m])), "pairs: best text": f(max(rho(tr[e], Hr[m]) for e in E)), "proxy median": f(np.median(pr)), "proxy best": f(max(pr)), "pairs: proxy median": f(np.median(prr)), "pairs: proxy best": f(max(prr)),
                    "pairs: greybox given all 7 proxies": f(part(ar, Hr[m], [Hr[x] for x in o])), "pairs: greybox given all 7 proxies and all text": f(part(ar, Hr[m], [Hr[x] for x in o] + list(tr.values())))}
        r["mean"] = {k: f(np.mean([r[m][k] for m in M])) for k in r[M[0]]}; out[name if d is None else f"depth index {d}"] = r
        print(name, d, json.dumps(r["mean"])); [print("   ", m, r[m]) for m in M] if d is None else None
(R / "results/t1/checks/reader2.json").write_text(json.dumps({"note": __doc__, **out}, indent=1))
