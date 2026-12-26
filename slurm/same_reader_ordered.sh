#!/bin/bash
# scripts/335 and 336 in one job, most needed parts first (scripts/345). One GPU. Continues after a stop.
export PYTHONPATH=/home/arya/graybox/src:/home/arya/graybox/scripts:/home/arya/graybox/web:/home/arya/new_safety/cape/src:/home/arya/new_safety/cape/scripts; PY=/data/models/cape_ws/venv/bin/python; cd /home/arya/graybox; O=/data/models/graybox_ws/outputs/same_reader
(exec 3<>/dev/tcp/127.0.0.1/8691) 2>/dev/null && { echo "ORD FAILED port in use"; exit 1; }
$PY -W ignore scripts/345_same_reader_ordered.py || { echo "ORD FAILED"; exit 1; }
[ $(ls $O/ask_*.json $O/judge12_*.json | grep -vc smoke) = 11 ] && [ $(ls $O/fjudge_*.done $O/one12_*.done $O/fask_*.done | grep -vc smoke) = 16 ] && echo "ORD EVERYTHING DONE $(date)" || { echo "ORD FAILED incomplete"; exit 1; }
