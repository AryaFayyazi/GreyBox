#!/bin/bash
# G89, Muse-Glimmer: the 32-answer self-check, served by vLLM 0.30 (scripts/311_g89_muse.py). Smoke run first. The checklist judge needs no change: its judge is always Gemma-4.
P=/data/models/cape_ws/venv/bin/python; S=scripts/311_g89_muse.py; O=/data/models/graybox_ws/outputs/g89; export PYTHONPATH=src:scripts
$P -W ignore $S script=294_g89_strong_baselines.py stage=run arm=self32 actor=museglimmer port=8395 limit=8 || { echo "G89 SMOKE FAILED muse"; exit 1; }
[ -f $O/museglimmer_self32.parquet ] || $P -W ignore $S script=294_g89_strong_baselines.py stage=run arm=self32 actor=museglimmer port=8395 || echo "G89 FAILED museglimmer self32"
echo "G89 ALL DONE muse self32 $(date)"
