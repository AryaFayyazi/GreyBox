#!/bin/bash
# G89, second GPU: the 32-answer self-check of gpt-oss and Muse-Glimmer (same locked script and settings as slurm/g89a.sh; only the port differs, because another server runs on this machine)
P=/data/models/cape_ws/venv/bin/python; S=scripts/294_g89_strong_baselines.py; O=/data/models/graybox_ws/outputs/g89; export PYTHONPATH=src:scripts
for a in gptoss20b museglimmer; do [ -f $O/${a}_self32.parquet ] || $P -W ignore $S stage=run arm=self32 actor=$a port=8394 || echo "G89 FAILED $a self32"; done; echo "G89 ALL DONE self32 second GPU $(date)"
