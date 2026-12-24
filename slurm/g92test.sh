#!/bin/bash
# G92, held-out tasks. AGENTS and ARMS restrict the lists. Every arm of an agent runs with the same settings.
P=/data/models/cape_ws/venv/bin/python; S=scripts/307_g92_live_open.py; O=/data/models/graybox_ws/outputs/g92; export PYTHONPATH=src:scripts:/home/arya/new_safety/cape/src HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run() { a=$1; shift; if [ $a = museglimmer ]; then $P -W ignore scripts/311_g89_muse.py script=307_g92_live_open.py actor=$a "$@"; else $P -W ignore $S actor=$a "$@"; fi; }
for a in ${AGENTS:-gptoss20b gemma4 museglimmer}; do [ -s $O/cuts_$a.json ] || { echo "G92 TEST FAILED $a: no cuts"; continue; }
  case $a in gemma4) N=299; SD='[0]';; gptoss20b) N=458; SD='[0]';; museglimmer) N=168; SD='[0,1]';; qwen38) N=126; SD='[0]';; esac
  for m in ${ARMS:-none random dist judge geo self}; do [ $a = qwen38 ] && [ $m = self ] && continue
    for try in 1 2; do run $a stage=run arm=$m split=gb_live_4960 n=$N "seeds=$SD" port=${PORT:-8411} jport=${JPORT:-8412} 2>&1 | grep -E "G92|Error|episodes|/[0-9]+ [0-9]+s" | tail -12; done     # the second pass only fills episodes lost to a server error
  done; done; echo "G92 TEST ALL DONE $(date)"
