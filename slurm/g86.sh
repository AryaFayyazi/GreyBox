#!/bin/bash
set -uo pipefail
for a in gemma4 gptoss20b; do
  python scripts/288_g86_same_action.py stage=read actor=$a || echo "G86 READ FAILED $a"
  python scripts/288_g86_same_action.py stage=judge actor=$a || echo "G86 JUDGE FAILED $a"
done
echo "G86 ALL DONE"
