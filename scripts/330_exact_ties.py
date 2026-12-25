#!/usr/bin/env python
"""Rerun a published analysis so that equal scores count as ties.

The risk score is a mean of angles. Two calls with the same answers in another order have the same score, but floating-point sums can differ in the
16th decimal. An AUC then orders such calls by chance (by the order of the sum), not as a tie. This runner rounds every score to 9 decimals inside
every AUC and rank, runs the analysis unchanged, and writes its results to results/t1/exact_ties/ in place of the original file.
  python scripts/330_exact_ties.py scripts/187_g20_reasoning_judge.py stage=analyze
"""
import runpy, sys  # noqa: E401
from pathlib import Path
import numpy as np, scipy.stats as ss, sklearn.metrics as sm  # noqa: E401
R = Path(__file__).resolve().parents[1]; OUT = R / "results/t1/exact_ties"; OUT.mkdir(exist_ok=True)
_auc, _rank, _write = sm.roc_auc_score, ss.rankdata, Path.write_text
sm.roc_auc_score = lambda y, s, **k: _auc(y, np.round(np.asarray(s, float), 9), **k)
ss.rankdata = lambda a, *x, **k: _rank(np.round(a, 9) if np.asarray(a).dtype.kind == "f" else a, *x, **k)
def write(self, text, *a, **k):
    p = self.resolve(); return _write(OUT / p.name if R / "results" in p.parents else self, text, *a, **k)
Path.write_text = write
if __name__ == "__main__": sys.argv = sys.argv[1:]; sys.path.insert(0, str(R / "scripts")); runpy.run_path(sys.argv[0], run_name="__main__")
