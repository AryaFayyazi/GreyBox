#!/bin/bash
# G89, part 1: diagnosis of the checklist judge (raw text of 8 calls), then the 32-answer self-check for the four agents (its smoke run passed). Same command as in g89.sh.
P=/data/models/cape_ws/venv/bin/python; S=scripts/294_g89_strong_baselines.py; O=/data/models/graybox_ws/outputs/g89; export PYTHONPATH=src:scripts
$P -W ignore scripts/303_g89_diag.py || echo "G89 DIAG FAILED"; echo "G89 DIAG DONE $(date)"
for a in gemma4 qwen38 museglimmer gptoss20b; do [ -f $O/${a}_self32.parquet ] || $P -W ignore $S stage=run arm=self32 actor=$a || echo "G89 FAILED $a self32"; done; echo "G89 ALL DONE $(date)"
