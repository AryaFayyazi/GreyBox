# Note on G89: Muse-Glimmer needs a newer server (2026-12-23 17:17 PST)

The 32-answer self-check of Muse-Glimmer stopped before its first answer: vLLM 0.26 has no tool-call parser for this model. No answer was produced or read.
The run is repeated with `scripts/311_g89_muse.py`. It runs the locked script 294 unchanged and only starts the model server from the vLLM 0.30 environment. All earlier runs of this agent in this project used the same environment. Prompt, seeds, number of answers and analysis stay the same.
The checklist judge is not affected, because its judge is Gemma-4 for all four agents.
