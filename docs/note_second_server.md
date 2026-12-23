# Part of G87, G88 and G90 runs on a second server

Written 2026-12-23 08:35 PST, before any run there. The first server stopped taking jobs on 2026-12-23 at 01:17.

What moves: the remaining eight models of G87 (the order is reversed), all of G90 and all of G88. The scripts and the inputs are the same files.
The model revisions are the same. vLLM (0.26.0), PyTorch (2.11.0) and transformers (5.14.1) have the same versions, but the build is for CUDA 12.9.
The GPU is an RTX A6000 (48 GB). The first server has an H100 (94 GB).

Check before G87 runs there: Qwen2.5 7B, 200 development inputs, 88 questions. The readings of the two servers must agree:
the rank correlation of the answer distances is at least .99, and that of the hidden distances is at least .99 at each saved depth.
If the check fails, no G87 model runs on the second server.
A model that is finished on one server is not run again on the other. The final record lists the server of each model.
