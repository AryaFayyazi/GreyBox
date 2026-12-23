#!/bin/bash
# G91, state swap. STAGE=dev or test. For each agent a smoke run on two development pairs, then the run. A finished file is never read again.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S=/home/arya/graybox/scripts/301_g91_state_swap.py; O=/data/models/graybox_ws/outputs/g91; cd /home/arya/new_safety/cape; ST=${STAGE:-dev}
[ $ST = test ] && [ ! -f /home/arya/graybox/results/prereg_G91swap_lock.json ] && { echo "G91 SWAP: no lock"; exit 1; }
for a in ${AGENTS:-gemma4 museglimmer gptoss20b qwen38}; do P=/data/models/cape_ws/venv/bin/python; [ $a = museglimmer ] && P=/data/models/graybox_ws/venv_tf520/bin/python
  [ -f $O/${a}_swap_$ST.npz ] && continue
  if [ $ST = dev ]; then $P -W ignore $S stage=dev actor=$a limit=2 || { echo "G91 SWAP SMOKE FAILED $a"; continue; }; fi
  $P -W ignore $S stage=$ST actor=$a || echo "G91 SWAP FAILED $a"
done; echo "G91 SWAP ALL DONE $ST $(date)"
