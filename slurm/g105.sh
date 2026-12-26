#!/bin/bash
# G105 (docs/prereg_G105_self_check_32.md). One GPU. Checks the lock, a trial run on two pairs, the reads; analyses once.
cd /home/arya/graybox; P=/data/models/cape_ws/venv/bin/python; S=scripts/368_g105_self_check_32.py
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts
die() { echo "G105 FAILED $*"; exit 1; }
sha256sum -c docs/g105.sha256 || die lock
for a in gptoss20b gemma4; do
  $P $S stage=read actor=$a limit=2 port=8741 || die "trial $a"
  $P $S stage=read actor=$a port=8741 || $P $S stage=read actor=$a port=8742 || die "read $a"
done
[ -f results/t1/g105_self_check_32.json ] || $P $S stage=analyze || die analyze
echo "G105 ALL DONE $(date)"
