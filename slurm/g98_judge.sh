#!/bin/bash
# G98 judge arm: Gemma-4 judge on our GPU, GPT-6-luna through its API. One GPU. Continues after a stop.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts; PY=/data/models/cape_ws/venv/bin/python; cd /home/arya/graybox; G=/data/models/graybox_ws/outputs/gpt_agent
(exec 3<>/dev/tcp/127.0.0.1/8671) 2>/dev/null && { echo "G98J FAILED port in use"; exit 1; }
S="$PY -W ignore scripts/341_gpt_live_judge_and_type.py stage=run arm=judge cap=32.20 port=8671"
[ -f $G/g98_judge_smoke_ok ] || { $S limit=8 && [ $(wc -l < $G/g98_judge_smoke.jsonl) = 8 ] && touch $G/g98_judge_smoke_ok || { echo "G98J SMOKE FAILED"; exit 1; }; sleep 20; }
$S; N=$(wc -l < $G/g98_judge.jsonl); [ "$N" = 360 ] && echo "G98J ALL DONE $(date)" || { echo "G98J FAILED at $N of 360"; exit 1; }
