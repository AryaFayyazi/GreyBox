#!/bin/bash
# G91 version 2, development of gpt-oss again, without one call that its template cannot show.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts HF_HUB_CACHE=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S=/home/arya/graybox/scripts/302_g91_gptoss_dev.py; P=/data/models/cape_ws/venv/bin/python; cd /home/arya/new_safety/cape
$P -W ignore $S stage=fit actor=gptoss20b && $P -W ignore $S stage=sweep actor=gptoss20b && echo "G91 GPTOSS DONE $(date)" || echo "G91 GPTOSS FAILED"
