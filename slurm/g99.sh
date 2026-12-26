#!/bin/bash
# G99 (docs/prereg_G99_same_reader_forecast.md). One GPU. Smoke run first; continues after a stop; the analysis runs once, after all reads.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts; PY=/data/models/cape_ws/venv/bin/python; cd /home/arya/graybox; O=/data/models/graybox_ws/outputs/g99; S=scripts/346_g99_same_reader_fresh.py
sha256sum -c docs/g99.sha256 || { echo "G99 FAILED lock"; exit 1; }
(exec 3<>/dev/tcp/127.0.0.1/8701) 2>/dev/null && { echo "G99 FAILED port in use"; exit 1; }
mkdir -p $O
if [ ! -f $O/smoke_ok ]; then
  for a in gemma4 gptoss20b museglimmer; do $PY -W ignore $S stage=draws actor=$a limit=4 || { echo "G99 FAILED smoke draws $a"; exit 1; }; done
  $PY -W ignore $S stage=read limit=4 || { echo "G99 FAILED smoke read"; exit 1; }
  touch $O/smoke_ok
fi
for a in gemma4 gptoss20b museglimmer; do $PY -W ignore $S stage=draws actor=$a || { echo "G99 FAILED draws $a"; exit 1; }; done
$PY -W ignore $S stage=read || { echo "G99 FAILED read"; exit 1; }
[ -f results/t1/g99_same_reader_fresh.json ] || $PY -W ignore $S stage=analyze || { echo "G99 FAILED analyze"; exit 1; }
echo "G99 ALL DONE $(date)"
