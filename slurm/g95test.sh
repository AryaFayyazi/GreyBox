#!/bin/bash
# G95, held-out calls: needs the development fit of each agent.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S=/home/arya/graybox/scripts/314_g95_agent_slice.py; O=/data/models/graybox_ws/outputs/g95; cd /home/arya/new_safety/cape
for a in gemma4 gptoss20b qwen38 museglimmer; do P=/data/models/cape_ws/venv/bin/python; [ $a = museglimmer ] && P=/data/models/graybox_ws/venv_tf520/bin/python
  [ -f $O/${a}_test.npz ] && continue; [ -f $O/${a}_fit.npz ] || { echo "G95 TEST FAILED $a: no fit"; continue; }
  $P -W ignore $S stage=run split=test actor=$a || echo "G95 TEST FAILED $a"
done; ls $O/*_test.npz; echo "G95 ALL DONE test $(date)"
