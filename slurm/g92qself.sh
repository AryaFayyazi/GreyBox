#!/bin/bash
# G92, added arm: Qwen3.8 with its own 32-answer check. It continues from finished episodes after a requeue.
P=/data/models/cape_ws/venv/bin/python; S=scripts/334_g92_qwen_self.py; O=/data/models/graybox_ws/outputs/g92/qwen_self; L=/data/models/graybox_ws/slurm_logs; export PYTHONPATH=src:scripts:/home/arya/new_safety/cape/src HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
J=${SLURM_JOB_ID:-0}; n() { cat $O/$1 2>/dev/null | wc -l; }; mkdir -p $O
for q in 8461 8462; do (exec 3<>/dev/tcp/127.0.0.1/$q) 2>/dev/null && { echo "QSELF FAILED port $q is in use"; exit 1; }; done
[ -s $O/qwen38_core24b_cal_smoke.jsonl ] || $P -W ignore $S step=cal limit=3 > $L/g92qself_smoke_$J.txt 2>&1; [ -s $O/qwen38_core24b_cal_smoke.jsonl ] || { echo "QSELF FAILED smoke"; grep -nE "Error" $L/g92qself_smoke_$J.txt | tail -5 | cut -c1-300; exit 1; }
for t in 1 2 3; do [ $(n qwen38_core24b_cal.jsonl) -ge 60 ] && break; $P -W ignore $S step=cal > $L/g92qself_cal_${J}_$t.txt 2>&1; done; [ $(n qwen38_core24b_cal.jsonl) = 60 ] || { echo "QSELF FAILED cal $(n qwen38_core24b_cal.jsonl) of 60"; exit 1; }
[ -s $O/cuts_qwen38.json ] || $P -W ignore $S step=cut; [ -s $O/cuts_qwen38.json ] || { echo "QSELF FAILED cut"; exit 1; }
for t in 1 2 3; do [ $(n qwen38_gb_live_4960_self.jsonl) -ge 126 ] && break; $P -W ignore $S step=test > $L/g92qself_test_${J}_$t.txt 2>&1; done
[ $(n qwen38_gb_live_4960_self.jsonl) = 126 ] && echo "QSELF DONE $(date)" || echo "QSELF FAILED test $(n qwen38_gb_live_4960_self.jsonl) of 126"
