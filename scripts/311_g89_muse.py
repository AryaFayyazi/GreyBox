#!/usr/bin/env python
"""G89, Muse-Glimmer only: runs the locked script 294 (or its wrapper 304) unchanged, but the model server starts from the vLLM 0.30 environment, the only one that has this model's tool-call parser.
  script=294_g89_strong_baselines.py|304_g89_judgeck.py, then the usual arguments of that script   (GPU)"""
import runpy, sys
from pathlib import Path
s = next(x for x in sys.argv[1:] if x.startswith("script=")); f = Path(__file__).resolve().parent / s[7:]; assert "actor=museglimmer" in sys.argv
sys.argv = [str(f)] + [x for x in sys.argv[1:] if x != s]; sys.executable = "/data/models/cape_ws/envs/v030/bin/python"
runpy.run_path(str(f), run_name="__main__")
