#!/bin/bash
# G90: forced choice of the more similar message, eight open models. A short smoke run first.
P=/data/models/cape_ws/venv/bin/python; S=scripts/295_g90_forced_choice.py; O=/data/models/graybox_ws/outputs/g90; export PYTHONPATH=src:scripts
$P -W ignore $S stage=gen model=qwen25_7b limit=20 2>&1 | grep -vE "it/s|INFO|WARNING"; [ -f $O/qwen25_7b_smoke.npz ] || { echo "G90 SMOKE FAILED"; exit 1; }
for m in qwen25_7b llama31_8b mistral7b qwen3_8b phi4mini olmo3_7b gemma3_4b gptoss20b; do [ -f $O/$m.npz ] || $P -W ignore $S stage=gen model=$m 2>&1 | grep -vE "it/s|INFO|WARNING"; [ -f $O/$m.npz ] || echo "G90 FAILED $m"; done; echo "G90 ALL DONE $(date)"
