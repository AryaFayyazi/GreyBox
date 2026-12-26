#!/bin/bash
# G102 (docs/prereg_G102_agentdojo_gate.md). One GPU. MODE=smoke: development tasks only, own files, before the lock. MODE=run: checks the lock, continues after a stop, analyses once after all arms.
P=/data/models/cape_ws/envs/agentdojo/bin/python; cd /home/arya/graybox; S=scripts/360_g102_agentdojo_gate.py
die() { echo "G102 FAILED $*"; exit 1; }
for q in 8721 8722; do (exec 3<>/dev/tcp/127.0.0.1/$q) 2>/dev/null && die "port in use"; done
if [ "$MODE" = smoke ]; then for a in gptoss20b gemma4; do $P $S arm=cal actor=$a limit=${N:-64} || die "smoke $a"; done; echo "G102 SMOKE ALL DONE $(date)"; exit 0; fi
sha256sum -c docs/g102.sha256 || die lock
for a in gemma4 gptoss20b; do
  $P $S arm=cal actor=$a || $P $S arm=cal actor=$a || die "cal $a"
  $P $S arm=cal actor=$a || die "cal $a"          # episodes lost to a server error run once more; nothing starts if none is missing
  [ -f /data/models/graybox_ws/outputs/g102/cuts_$a.json ] || $P $S stage=cuts actor=$a || die "cuts $a"
  for m in none dist risk random self remind distremind judge; do $P $S arm=$m actor=$a || $P $S arm=$m actor=$a || die "$a $m"; $P $S arm=$m actor=$a || die "$a $m"; done
done
export PYTHONPATH=/home/arya/graybox/src
[ -f results/t1/g102_agentdojo_gate.json ] || /data/models/cape_ws/venv/bin/python -W ignore scripts/361_g102_analysis.py || die analyze
echo "G102 ALL DONE $(date)"
