#!/bin/bash
# G91, step 2. The held-out calls, once, with the doses of results/g91_doses.json.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S=/home/arya/graybox/scripts/298_g91_causal_state.py; O=/data/models/graybox_ws/outputs/g91; cd /home/arya/new_safety/cape
for a in gemma4 gptoss20b qwen38 museglimmer; do P=/data/models/cape_ws/venv/bin/python; [ $a = museglimmer ] && P=/data/models/graybox_ws/venv_tf520/bin/python
  [ -f $O/${a}_dev.npz ] || { echo "G91 no development stage for $a"; continue; }; [ -f $O/${a}_test.npz ] || $P -W ignore $S stage=test actor=$a || echo "G91 TEST FAILED $a"
done; echo "G91 TEST ALL DONE $(date)"
