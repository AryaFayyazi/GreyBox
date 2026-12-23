#!/bin/bash
# G91 version 2, development: smoke of all stages, then fit and sweep for each agent.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S=/home/arya/graybox/scripts/299_g91_causal_v2.py; O=/data/models/graybox_ws/outputs/g91; cd /home/arya/new_safety/cape
for a in gemma4 qwen38 museglimmer gptoss20b; do P=/data/models/cape_ws/venv/bin/python; [ $a = museglimmer ] && P=/data/models/graybox_ws/venv_tf520/bin/python
  { $P -W ignore $S stage=fit actor=$a limit=12 && $P -W ignore $S stage=sweep actor=$a limit=12 && $P -W ignore $S stage=test actor=$a limit=12; } || { echo "G91 SMOKE FAILED $a"; continue; }
  [ -f $O/${a}_v2fit.npz ] || $P -W ignore $S stage=fit actor=$a || { echo "G91 FIT FAILED $a"; continue; }
  [ -f $O/${a}_v2sweep.npz ] || $P -W ignore $S stage=sweep actor=$a || echo "G91 SWEEP FAILED $a"
done; echo "G91 DEV2 ALL DONE $(date)"
