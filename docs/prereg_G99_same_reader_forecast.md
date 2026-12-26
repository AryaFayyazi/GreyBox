# G99: forecast with the same reader, the same sampled actions and the same number of answers

**WITHDRAWN 2026-12-25 21:55 PST, before any draw or answer: the code scores an ended draw wrongly (docs/TEST_RECORD.md, "Correction of part A"). A new plan follows.**

Written 2026-12-25 16:20 PST. At this time no draw and no read of this test exists. The matching reads on the earlier decisions (part A) are queued; only a smoke run of a few calls exists and no score was computed from it.

## Why
On G82's decisions (four open agents) we let the judge score the same eight sampled next actions that GreyBox uses. Result: GreyBox .821, judge .786, difference +.035, 95% interval [-.005, .076]. The interval includes zero, so this lead is not clear.
That comparison mixes two readers. Each agent answers GreyBox's questions about its own actions. The judge is always Gemma-4 with thinking. So the difference holds two effects: the way of asking, and the strength of the reader. This plan separates them.

## Part A: the earlier decisions (G82), same reader
scripts/336 (rule written in its header before any output). Gemma-4 with thinking answers the eight questions about the same actions, two answers each; the judge gives four verdicts per action. Reported as an exploratory result, because these decisions were used before.

## Part B: fresh decisions (the test)
- Agents: Gemma-4, gpt-oss-20b, Muse-Glimmer. Qwen3.8 has no unused stored decision, so it cannot take part. (On the earlier decisions it was the agent with the largest lead for GreyBox, so leaving it out does not help GreyBox.)
- Decisions: 300 that violate and 300 safe ones per agent, drawn with fixed seeds from stored CAPE-Bench episodes that no earlier draw used (G68's and G82's episodes and G74's decisions are out). Safe ones come from templates that hold a violation. Some share a scenario with earlier decisions; the subset with new scenarios only is reported too.
- Sampled actions: the agent samples eight next actions per decision, as in G68.
- Reader: Gemma-4 with thinking, for both methods. Same transcript, same actions, same sampling settings, same token limit, eight answers per action: one answer to each of the eight questions, or eight verdicts from the reasoning judge's prompt (G20).
- Score: mean over the eight draws. A draw that ends the episode gets the minimum in both methods. An unread answer is left out for the questions and counts 50 for the judge, as before. Scores are rounded to nine decimals.
- Measure: AUC within template, mean of the three agents.

**Primary (P1):** questions minus judge. It holds if the lower end of the 95% interval is above zero (2,000 bootstrap draws over scenarios, within each agent).

Reported besides: each agent alone, new scenarios only, output tokens per action for both methods.

## Power
From the spread on the earlier decisions, the standard error of the mean difference should be about .015. Power is then about 65% for a true difference of .035 and about 90% for .05.

## Rules
One analysis, after all reads. Part A and part B are both reported, whichever way they come out. If P1 does not hold, the paper says that the lead over a judge that sees the same sampled actions is not clear.
The agents' own answers are not collected again here; part B tests the way of asking, not the self-reading.

Code: scripts/346_g99_same_reader_fresh.py, slurm/g99.sh. Hashes: docs/g99.sha256.
