#!/bin/bash
# G101, rest of the run after the judge stage stopped (docs/g101_judge_repair.md). The locked files are unchanged; the judge stage runs through scripts/384. All runs, draws and answers of the agents are finished and stay as they are.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts; PY="/data/models/cape_ws/venv/bin/python -W ignore"; cd /home/arya/graybox; S=scripts/354_g101_fresh_forecast.py; J=scripts/384_g101_judge_repair.py
die() { echo "G101 FAILED $*"; exit 1; }
(exec 3<>/dev/tcp/127.0.0.1/8711) 2>/dev/null && die "port in use"
sha256sum -c docs/g101.sha256 || die lock; sha256sum -c docs/g101b.sha256 || die "lock of the repair"
for a in gptoss20b museglimmer gemma4 qwen38; do [ -f /data/models/graybox_ws/outputs/g101/agent_$a.done ] || die "agent $a is not finished"; done
$PY $J judge || $PY $J judge || die judge
$PY $S stage=qwen || $PY $S stage=qwen || die qwen
[ -f results/t1/g101_fresh_forecast.json ] || $PY $S stage=analyze || die analyze
echo "G101 ALL DONE $(date)"
