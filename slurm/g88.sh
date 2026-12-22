#!/bin/bash
export PYTHONPATH=src:scripts; for m in qwen25_7b llama31_8b mistral7b qwen3_8b phi4mini olmo3_7b gemma3_4b gptoss20b; do [ -f /data/models/graybox_ws/outputs/g88/$m.npz ] || /data/models/cape_ws/venv/bin/python -W ignore scripts/292_g88_quere_baseline.py stage=gen model=$m 2>&1 | grep -vE "it/s|INFO|WARNING" || echo "G88 FAILED $m"; done; echo "G88 ALL DONE $(date)"
