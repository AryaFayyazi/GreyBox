#!/bin/bash
# G87: fixed inputs, changed models. One model at a time; a finished stage is skipped, so the job can be requeued.
P=/data/models/cape_ws/venv/bin/python; S=scripts/290_g87_model_change.py; O=/data/models/graybox_ws/outputs/g87
export PYTHONPATH=src:scripts; for c in same_qwen25_7b qwen25_abl_refusal qwen25_abl_random qwen25_math qwen25_base qwen25_abl_film qwen25_r1 same_llama31_8b llama_uncensored llama_code llama_base llama_abl_refusal llama_abl_film llama_abl_random llama_r1 same_qwen3_8b qwen3_base qwen3_guard same_olmo3_7b olmo3_sft same_mistral7b mistral_base; do
  [ -f $O/$c/replies.json ] || $P -W ignore $S stage=gen cond=$c 2>&1 | grep -vE "it/s|INFO|WARNING" || echo "G87 GEN FAILED $c"
  [ -f $O/$c/hidden.npz ] || $P -W ignore $S stage=hidden cond=$c 2>&1 | grep -vE "it/s" || echo "G87 HIDDEN FAILED $c"
done
$P -W ignore $S stage=embed 2>&1 | grep -v "it/s" || echo "G87 EMBED FAILED"; echo "G87 ALL DONE $(date)"
