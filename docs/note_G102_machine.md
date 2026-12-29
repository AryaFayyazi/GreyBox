# G102 runs on another server of our group

Written 2026-12-28 17:03 PST, before the first run of any arm.

All arms of G102 run on one H200 (143 GB) instead of the H100 (94 GB) of the first server. The scripts, the plan and their hashes are the locked ones. The model files and the software are copies of those on the first server.
Before the locked run, the smoke mode of slurm/g102.sh runs there on development tasks only, in its own files. It checks the programs; no result is taken from it.
All arms and both agents run on this one machine, so the comparison between arms does not mix machines.
