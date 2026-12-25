#!/bin/bash
# the judge with the same sampled actions as GreyBox, and one question with 16 answers (scripts/336), Gemma-4. One GPU. Continues after a stop.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts; PY=/data/models/cape_ws/venv/bin/python; cd /home/arya/graybox; O=/data/models/graybox_ws/outputs/same_reader; S="$PY -W ignore scripts/336_judge_sampled_actions.py stage=gpu port=8661"; mkdir -p $O
(exec 3<>/dev/tcp/127.0.0.1/8661) 2>/dev/null && { echo "FJ FAILED port in use"; exit 1; }
[ -f $O/smoke336_ok ] || { $S limit=4 && [ $(ls $O/*_smoke4.done | wc -l) = 16 ] && touch $O/smoke336_ok || { echo "FJ SMOKE FAILED"; exit 1; }; }
$S && [ $(ls $O/*.done | grep -vc smoke) = 16 ] && echo "FJ ALL DONE $(date)" || { echo "FJ FAILED"; exit 1; }
