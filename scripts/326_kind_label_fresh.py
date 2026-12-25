#!/usr/bin/env python
"""Blank cells of the agreement table (2026-12-24, descriptive): agreement of the label of the kind with the true distances on the 1,000 new inputs (recipe of scripts/168 on the test inputs)."""
import importlib.util, json, sys  # noqa: E401
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts")]; sys.argv = ["x", "part=none"]
s = importlib.util.spec_from_file_location("chk", R / "scripts/289_geometry_checks_exploratory.py"); X = importlib.util.module_from_spec(s); s.loader.exec_module(X)
old = json.loads((R / "results/t1/kind_baseline_exploratory.json").read_text()); old = {"test": old["G1"]["models"], "fresh": old["G6"]["models"]}; out = {}
for S in ("test", "fresh"):
    P, H, E, kind = X.load(S); D = (kind[:, None] != kind[None]).astype(float); out[S] = {m: round(float(X.rho(X.rk(D), X.rk(X.dH(H[m][:, X.LAY[m]])))), 4) for m in X.M}
for S in out: print(S, {m: (out[S][m], old[S][m]["rho_kind"]) for m in X.M}); assert all(abs(out[S][m] - old[S][m]["rho_kind"]) < 2e-3 for m in X.M), S
print("KIND LABEL CHECK DONE")
