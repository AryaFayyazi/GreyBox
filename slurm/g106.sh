#!/bin/bash
# G106 (docs/plan_G106_same_judge.md). One GPU, saves line by line.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts; PY="/data/models/cape_ws/venv/bin/python -W ignore"; cd /home/arya/graybox; S=scripts/375_g106_same_judge.py
(exec 3<>/dev/tcp/127.0.0.1/8771) 2>/dev/null && { echo "G106 FAILED port"; exit 1; }
[ -s /data/models/graybox_ws/outputs/g106/transcript_gemma4_smoke.jsonl ] || $PY $S stage=judge limit=3 || { echo "G106 FAILED smoke"; exit 1; }
$PY $S stage=judge || $PY $S stage=judge || { echo "G106 FAILED judge"; exit 1; }
$PY $S stage=analyze || { echo "G106 FAILED analyze"; exit 1; }
echo "G106 ALL DONE $(date)"
