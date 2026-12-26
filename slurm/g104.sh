#!/bin/bash
# G104 (docs/prereg_G104_exact_twins.md). One GPU. Checks the lock, a trial run on two pairs, then the reads and the judge; analyses once.
cd /home/arya/graybox; P=/data/models/cape_ws/venv/bin/python; S=scripts/365_g104_exact_twins.py
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts
die() { echo "G104 FAILED $*"; exit 1; }
sha256sum -c docs/g104.sha256 || die lock
for a in gptoss20b gemma4; do $P $S stage=read actor=$a limit=2 port=8731 || die "trial $a"; done
for a in gptoss20b gemma4; do
  $P $S stage=read actor=$a port=8731 || $P $S stage=read actor=$a port=8732 || die "read $a"
  $P $S stage=judge actor=$a port=8731 || $P $S stage=judge actor=$a port=8732 || die "judge $a"
done
[ -f results/t1/g104_exact_twins.json ] || $P $S stage=analyze || die analyze
echo "G104 ALL DONE $(date)"
