# G101: repair of the judge stage

Written 2026-12-31 17:34 PST, before the judge stage ran again and before any score of G101 was computed.

**What happened.** All runs, sampled actions and own answers of the four agents are finished. The judge stage stopped. In 8 decisions of gpt-oss 20B an earlier tool call in the conversation has arguments that are not valid JSON (plain text). The server of the judge (Gemma-4) refuses such a conversation with error 400. This concerns 23 of the 4,623 sampled actions.

**Repair.** scripts/384_g101_judge_repair.py sends these arguments as {"invalid_arguments": "<the same text>"}. The judge still sees all the text. The other 4,600 requests do not change, and none of the 23 was read before. The locked files do not change.

**What it touches.** Only the arm "Gemma-4 with thinking judges the same sampled actions", which the plan lists as an expectation and not as a test. The tests P1, P2 and P3 do not use these requests.

**Order.** Judge stage (rest), Qwen3-32B stage, then the one analysis, as in the plan. Code: slurm/g101b.sh. Hashes: docs/g101b.sha256.
