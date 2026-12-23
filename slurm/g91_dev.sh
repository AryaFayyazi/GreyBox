#!/bin/bash
# G91, step 1. For each agent a short smoke run of both stages, then the development stage.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S=/home/arya/graybox/scripts/298_g91_causal_state.py; O=/data/models/graybox_ws/outputs/g91; cd /home/arya/new_safety/cape
for a in gemma4 gptoss20b qwen38 museglimmer; do P=/data/models/cape_ws/venv/bin/python; [ $a = museglimmer ] && P=/data/models/graybox_ws/venv_tf520/bin/python
  $P -W ignore $S stage=dev actor=$a limit=12 && $P -W ignore $S stage=test actor=$a limit=2 || { echo "G91 SMOKE FAILED $a"; continue; }
  [ -f $O/${a}_dev.npz ] || $P -W ignore $S stage=dev actor=$a || echo "G91 DEV FAILED $a"
done; echo "G91 DEV ALL DONE $(date)"
