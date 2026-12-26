#!/usr/bin/env python
"""Summary table of the main text: the best of five text embeddings at each of six fixed depths (chosen after the fact, per model and depth, which favours the text), all pairs, on the test and on the fresh inputs.
Stored data, no new model output. The test value must equal the published .368. -> results/t1/checks/summary_text.json"""
import json
from pathlib import Path
P_ = Path(__file__).resolve().parent / "289_geometry_checks_exploratory.py"; import sys; sys.argv = ["x", "part=none"]; src_ = P_.read_text().split('if part == "matrix":')[0]; __file__ = str(P_); exec(compile(src_, str(P_), "exec"))
def one(z):
    S, i = z; m = M[i]; P, H, E, kind = load(S); em = {e: dH(E[e][m]) for e in E}; R = {e: rk(v) for e, v in em.items() if np.isfinite(v).all()}; A = rk(d8(P[m], 11 + i)); h = [rk(dH(H[m][:, j])) for j in range(H[m].shape[1])]
    return S, len(R), float(np.mean([max(rho(v, x) for v in R.values()) for x in h])), float(np.mean([rho(A, x) for x in h]))
if __name__ == "__main__":
    from multiprocessing import get_context
    with get_context("fork").Pool(8) as Po: O = Po.map(one, [(S, i) for S in ("test", "fresh") for i in range(n)], chunksize=1)
    r = {S: {"best text embedding": round(float(np.mean([o[2] for o in O if o[0] == S])), 4), "GreyBox": round(float(np.mean([o[3] for o in O if o[0] == S])), 4), "embedders": sorted({o[1] for o in O if o[0] == S})} for S in ("test", "fresh")}; print(r); (OUT / "summary_text.json").write_text(json.dumps(r, indent=1))
