#!/bin/bash
# G101 (docs/prereg_G101_fresh_forecast.md). One GPU. MODE=smoke: a few calls in their own files, before the lock. MODE=run: checks the lock, continues after a stop, analyses once after all reads.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts; PY="/data/models/cape_ws/venv/bin/python -W ignore"; cd /home/arya/graybox; S=scripts/354_g101_fresh_forecast.py
die() { echo "G101 FAILED $*"; exit 1; }
(exec 3<>/dev/tcp/127.0.0.1/8711) 2>/dev/null && die "port in use"
mkdir -p /data/models/graybox_ws/outputs/g101; L=""
if [ "$MODE" = smoke ]; then L="limit=3"; else sha256sum -c docs/g101.sha256 || die lock; fi
for a in gptoss20b museglimmer gemma4 qwen38; do $PY $S stage=agent actor=$a $L || $PY $S stage=agent actor=$a $L || die "agent $a"; done
$PY $S stage=judge $L || $PY $S stage=judge $L || die judge
$PY $S stage=qwen $L || die qwen
[ "$MODE" = smoke ] && { echo "G101 SMOKE ALL DONE $(date)"; exit 0; }
[ -f results/t1/g101_fresh_forecast.json ] || $PY $S stage=analyze || die analyze
echo "G101 ALL DONE $(date)"
