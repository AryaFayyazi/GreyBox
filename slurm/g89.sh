#!/bin/bash
# G89: stronger rivals at the call. A short smoke run first; a failed smoke stops the job.
P=/data/models/cape_ws/venv/bin/python; S=scripts/294_g89_strong_baselines.py; O=/data/models/graybox_ws/outputs/g89; export PYTHONPATH=src:scripts
for m in self32 judgeck; do $P -W ignore $S stage=run arm=$m actor=gemma4 limit=8 || { echo "G89 SMOKE FAILED $m"; exit 1; }; done
for a in gemma4 qwen38 museglimmer gptoss20b; do for m in self32 judgeck; do [ -f $O/${a}_$m.parquet ] || $P -W ignore $S stage=run arm=$m actor=$a || echo "G89 FAILED $a $m"; done; done; echo "G89 ALL DONE $(date)"
