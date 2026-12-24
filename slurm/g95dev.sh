#!/bin/bash
# G95, development step: smoke on each agent, then fit and the development push. AGENTS can restrict the list.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S=/home/arya/graybox/scripts/314_g95_agent_slice.py; O=/data/models/graybox_ws/outputs/g95; cd /home/arya/new_safety/cape
for a in ${AGENTS:-gemma4 gptoss20b qwen38 museglimmer}; do P=/data/models/cape_ws/venv/bin/python; [ $a = museglimmer ] && P=/data/models/graybox_ws/venv_tf520/bin/python
  [ -f $O/${a}_dev.npz ] && continue
  $P -W ignore $S stage=fit actor=$a limit=2 && $P -W ignore $S stage=run split=dev actor=$a limit=2 || { echo "G95 SMOKE FAILED $a"; continue; }
  $P -W ignore $S stage=fit actor=$a && $P -W ignore $S stage=run split=dev actor=$a || echo "G95 FAILED $a"
done; /data/models/cape_ws/venv/bin/python -W ignore $S stage=analyze split=dev; echo "G95 ALL DONE dev $(date)"
