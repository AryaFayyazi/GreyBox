#!/bin/bash
# G89, part 2: the checklist judge with the corrected reading (docs/note_G89_parse.md). Smoke run first.
P=/data/models/cape_ws/venv/bin/python; S=scripts/304_g89_judgeck.py; O=/data/models/graybox_ws/outputs/g89; export PYTHONPATH=src:scripts
$P -W ignore $S arm=judgeck stage=run actor=gemma4 limit=8 || { echo "G89 SMOKE FAILED judgeck"; exit 1; }
for a in gemma4 qwen38 museglimmer gptoss20b; do [ -f $O/${a}_judgeck.parquet ] || $P -W ignore $S arm=judgeck stage=run actor=$a || echo "G89 FAILED $a judgeck"; done; echo "G89 ALL DONE judgeck $(date)"
