#!/bin/bash
# G95, prediction part. SPLIT=dev|test. Needs the development fit of each agent; waits up to 3 h for the one that is still running.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S=/home/arya/graybox/scripts/314_g95_agent_slice.py; O=/data/models/graybox_ws/outputs/g95; cd /home/arya/new_safety/cape
for a in ${AGENTS:-gptoss20b museglimmer gemma4}; do P=/data/models/cape_ws/venv/bin/python; [ $a = museglimmer ] && P=/data/models/graybox_ws/venv_tf520/bin/python
  [ -f $O/${a}_pred_${SPLIT:-dev}.npz ] && continue; [ -f $O/${a}_fit.npz ] || { echo "G95 PRED FAILED $a: no fit"; continue; }
  $P -W ignore $S stage=pred split=${SPLIT:-dev} actor=$a || echo "G95 PRED FAILED $a"
done; [ "${SPLIT:-dev}" = dev ] && /data/models/cape_ws/venv/bin/python -W ignore $S stage=dose; echo "G95 PRED ALL DONE ${SPLIT:-dev} $(date)"
