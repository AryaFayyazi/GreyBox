#!/bin/bash
# G92, held-out tasks for Qwen3.8: the same arguments as g92test.sh, plus the memory split of its calibration for the judge arm (one GPU for both). Two jobs may share the arm list: each arm is claimed once.
P=/data/models/cape_ws/venv/bin/python; S=scripts/307_g92_live_open.py; O=/data/models/graybox_ws/outputs/g92; L=/data/models/graybox_ws/slurm_logs; export PYTHONPATH=src:scripts:/home/arya/new_safety/cape/src HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=${PORT:?}; j=${JPORT:?}; J=${SLURM_JOB_ID:-0}
for i in $(seq 180); do [ -e $O/cuts_qwen38.published ] && break; sleep 20; done      # the cuts are public before the first test episode
[ -s $O/cuts_qwen38.json ] && [ -e $O/cuts_qwen38.published ] || { echo "G92 TEST FAILED qwen38: cuts not published"; exit 1; }
for q in $p $j; do (exec 3<>/dev/tcp/127.0.0.1/$q) 2>/dev/null && { echo "G92 FAILED port $q is in use"; exit 1; }; done
for m in dist geo judge none random; do mkdir $O/claim_qwen38_$m 2>/dev/null || continue; echo "ARM $m START $(date)"
  for try in 1 2; do $P -W ignore $S stage=run actor=qwen38 arm=$m split=gb_live_4960 n=126 "seeds=[0]" port=$p jport=$j "mem=[.47,.43]" > $L/g92testq_${J}_${m}_$try.txt 2>&1; grep -E "G92 RUN DONE|Error:|/126 " $L/g92testq_${J}_${m}_$try.txt | cut -c1-300 | tail -4; done      # the second pass only fills episodes lost to a server error
  n=$(cat $O/qwen38_gb_live_4960_$m.jsonl 2>/dev/null | wc -l); [ $n = 126 ] && echo "ARM $m COMPLETE $(date)" || echo "G92 TEST FAILED arm $m: $n of 126"
done; echo "G92 TESTQ JOB DONE $(date)"
