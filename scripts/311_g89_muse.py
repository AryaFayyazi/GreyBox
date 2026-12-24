#!/usr/bin/env python
"""G89, Muse-Glimmer only: runs the locked script 294 (or its wrapper 304) unchanged, but the model weights come from the folder that has them, and the model server starts from the vLLM 0.30 environment, the only one that has this model's tool-call parser.
  script=294_g89_strong_baselines.py|304_g89_judgeck.py, then the usual arguments of that script   (GPU)"""
import runpy, sys
from pathlib import Path
s = next(x for x in sys.argv[1:] if x.startswith("script=")); f = Path(__file__).resolve().parent / s[7:]; assert "actor=museglimmer" in sys.argv
sys.argv = [str(f)] + [x for x in sys.argv[1:] if x != s]; sys.executable = "/data/models/cape_ws/envs/v030/bin/python"
sys.path[:0] = ["/home/arya/new_safety/cape/src"]
import cape.models.load as load                                      # the newest local folder of this model has no weight files; this is the folder of all earlier runs (as in scripts/299)
W = "/data/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68"; old = load.model_path; load.model_path = lambda m, *a, **k: W if "Muse-Glimmer" in str(m) else old(m, *a, **k)
runpy.run_path(str(f), run_name="__main__")
