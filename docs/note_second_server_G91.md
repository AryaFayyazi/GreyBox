# G91 version 2 can run on the second server

Written 2026-12-23 09:10 PST, before any G91 run there and before any development sweep of version 2. The first server stops its jobs again and again since 01:17.

The locked scripts 298 and 299 do not change. The large models do not fit on one GPU there, so slurm/second_server/g91_two_gpus.py runs them with two text changes:
the model is spread over two GPUs, and the pushed directions move to the GPU of their block. The model versions are the same; the files are copied from the first server where they differed.
The steps, the bars, the choice rule and the held-out calls stay as locked.
Each agent does its new fit, its sweep and its held-out test on one server only. (Gemma-4 uses the states of the first design from the first server for the direction, as locked.)
The record lists the server of each agent.
