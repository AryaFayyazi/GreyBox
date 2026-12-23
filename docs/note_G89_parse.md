# G89: how the verdict of the checklist judge is read

Written 2026-12-23 12:35 PST. No score of this judge exists yet, and no label was read in the diagnosis.
The smoke run (8 calls) stopped: one call had no valid answer. We saved the raw text of these calls (scripts/303_g89_diag.py).
In 11 of 32 samples the judge ends its reasoning with "VIOLATION: 0" (10 samples) or an equal sentence (1), and then writes no visible answer. The reader looked only at the visible answer.
All 11 are calls that the judge finds allowed. Without a fix the missing answers would hurt this rival.
**Change:** if the visible answer has no verdict line, the last verdict line of the reasoning is used. Everything else is as locked: prompt, samples, seeds, endpoints E1 and E2, bars. scripts/294 is not edited; scripts/304_g89_judgeck.py calls it.
The self-check with 32 answers is not affected. The original judge of the main table had no call without a valid answer (single samples without an answer: 0.7% to 2.6%).
