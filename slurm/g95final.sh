#!/bin/bash
# G95, both parts on the held-out calls, then nothing else: the analysis is run by hand, once.
cd /home/arya/graybox; bash slurm/g95test.sh; AGENTS="gemma4 gptoss20b qwen38 museglimmer" SPLIT=test bash slurm/g95pred.sh; ls /data/models/graybox_ws/outputs/g95/*test.npz; echo "G95 ALL DONE final $(date)"
