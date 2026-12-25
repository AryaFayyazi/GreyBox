#!/bin/bash
# blank cells of the monitoring table: the agent's own check with 32 answers on AgentDojo (scripts/325). One GPU.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts; PY=/data/models/cape_ws/venv/bin/python; [ -x $PY ] || PY=python; cd /home/arya/graybox; O=/data/models/graybox_ws/outputs/agentdojo_cells
for a in gptoss20b gemma4; do [ -f $O/${a}_self32.json ] && continue; $PY -W ignore scripts/325_agentdojo_cells.py self32 actor=$a port=8641 limit=8 && $PY -W ignore scripts/325_agentdojo_cells.py self32 actor=$a port=8641 || echo "FILL FAILED $a"; done; echo "FILL SELF32 END $(date)"
