#!/bin/bash
# same reader (Gemma-4 with thinking) for GreyBox's questions and for the judge, 16 answers each (scripts/335). One GPU. Continues after a stop.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts; PY=/data/models/cape_ws/venv/bin/python; cd /home/arya/graybox; O=/data/models/graybox_ws/outputs/same_reader; S="$PY -W ignore scripts/335_same_reader.py stage=gpu port=8651"; mkdir -p $O
(exec 3<>/dev/tcp/127.0.0.1/8651) 2>/dev/null && { echo "SAMER FAILED port in use"; exit 1; }
[ -f $O/smoke_ok ] || { $S limit=6 && [ $(ls $O/*_smoke6.json | wc -l) = 11 ] && touch $O/smoke_ok || { echo "SAMER SMOKE FAILED"; exit 1; }; }
$S && [ $(ls $O/ask_*.json $O/judge12_*.json | grep -vc smoke) = 11 ] && echo "SAMER ALL DONE $(date)" || { echo "SAMER FAILED"; exit 1; }
