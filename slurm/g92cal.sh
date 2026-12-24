#!/bin/bash
# G92, calibration on development tasks (core24b), no gate. AGENTS restricts the list. A smoke run (3 tasks) comes first for each agent.
P=/data/models/cape_ws/venv/bin/python; S=scripts/307_g92_live_open.py; O=/data/models/graybox_ws/outputs/g92; export PYTHONPATH=src:scripts:/home/arya/new_safety/cape/src HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run() { a=$1; shift; if [ $a = museglimmer ]; then $P -W ignore scripts/311_g89_muse.py script=307_g92_live_open.py actor=$a "$@"; else $P -W ignore $S actor=$a "$@"; fi; }
F='INFO|HTTP|WARNING|it/s|Loading'
for a in ${AGENTS:-gptoss20b gemma4 museglimmer}; do X=""; N=96; [ $a = qwen38 ] && { X='scorers=[geo,judge]'; N=60; }; [ $a = gptoss20b ] && N=132; [ $a = gemma4 ] && N=104
  run $a stage=run arm=cal split=core24b n=$N limit=3 port=${PORT:-8411} jport=${JPORT:-8412} $X 2>&1 | grep -vE "$F" | tail -30; [ -s $O/${a}_core24b_cal_smoke.jsonl ] || { echo "G92 SMOKE FAILED $a"; continue; }
  run $a stage=run arm=cal split=core24b n=$N port=${PORT:-8411} jport=${JPORT:-8412} $X 2>&1 | grep -vE "$F" | tail -30; run $a stage=cuts 2>&1 | tail -1 || echo "G92 FAILED $a"
done; echo "G92 CAL ALL DONE $(date)"
