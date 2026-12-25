#!/bin/bash
# blank cells of the monitoring table: true states of the AgentDojo calls (scripts/325), 16-bit weights. One GPU.
export PYTHONPATH=src:scripts:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts; P=/data/models/cape_ws/venv/bin/python; O=/data/models/graybox_ws/outputs/agentdojo_cells
for a in gptoss20b gemma4; do [ -f $O/${a}_states.npz ] || $P -W ignore scripts/325_agentdojo_cells.py states actor=$a || echo "FILL FAILED states $a"; done; echo "FILL STATES END $(date)"
