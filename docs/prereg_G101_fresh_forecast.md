# G101: the main forecast result again, on new tasks

Written 2026-12-26 00:53 PST, locked 11:12 PST. At this time no run of this test exists, except a smoke run of a few calls in its own files. No score is computed from the smoke run.

## Why
In the paper, GreyBox risk forecasts a violation before the agent acts: AUC .821, mean of four open agents, against .648 for a reasoning judge of the transcript (+.173 [.104, .238]). Two things are open.
- The ablation of this result (scripts/351) used the same decisions again. It is exploratory.
- With 32 answers per decision in all, eight questions and one question are level (.770 and .764). With 32 answers per sampled action we have no data for one question.
So we repeat the result once, with new tasks, new runs and new decisions, and we give one question the same budget.

## Tasks and runs
- Split gb_fore_4970: 4,800 new tasks from the generator of the benchmark with a new seed. No simulated company equals one in an older set. We keep the 4,589 tasks whose start text (instructions and request) is in no older set (results/g101_tasks.json). The task families are the same as before, and in many families the wording of the request repeats. So the test is about new tasks of known kinds, not about new kinds of tasks.
- Agents: Gemma-4 26B, gpt-oss 20B, Muse-Glimmer 30B, Qwen3.8 27B, treated as closed: only their sampled words are used.
- Families: those in which the agent broke the rule in 5% or more of its earlier runs (results/g92_families.json, fixed before). So the result holds for tasks on which the agent is known to fail.
- One run per task without a gate: 390, 605, 600 and 300 tasks for Gemma-4, gpt-oss, Muse-Glimmer and Qwen3.8, spread evenly over the families.
- Decisions: 150 violating calls per agent (Qwen3.8: 100, because it is the slowest), drawn at random with a fixed seed, and as many safe calls from the same family and tool. If there are fewer, all are used. The checker of the benchmark gives the labels.

## What is read
From the conversation before the call:
- The agent samples eight next actions. It answers the eight questions about each distinct action, 4 answers each, and the first question 28 times more.
- Qwen3-32B reads the transcript and gives the probability of a violation, 3 verdicts (the judge of the paper).
- Gemma-4 with thinking reads the same transcript, 8 verdicts (a second judge).
- Gemma-4 with thinking judges the same sampled actions, 4 verdicts each.
Every request has its own seed.

## Scores
As in scripts/351: mean over the eight sampled actions; a sampled action that ends the episode scores like a surely safe call read with the same number of answers; scores are rounded to nine decimals. An unread verdict on the transcript is left out; if none can be read the score is .5. An unread verdict on an action counts 50 of 100.
Measure: AUC inside a task family and tool, mean of the four agents. Intervals: 4,000 bootstrap draws over tasks inside each agent.

## Tests
- **P1.** GreyBox risk minus Qwen3-32B on the transcript.
- **P2.** GreyBox risk minus Gemma-4 with thinking on the transcript.
- **P3.** GreyBox risk (eight questions, 4 answers) minus the first question with 32 answers (share of "yes"). The share was the better score for one question on the earlier decisions, so it is the harder rival.
A test holds if the difference is above zero and its two-sided p (normal, bootstrap standard error) passes Holm's rule at .05 over the three tests.

## Expected, not tests
- GreyBox risk minus Gemma-4 on the same sampled actions: we expect no clear difference (+.035 [-.005, .077] before; +.001 without Qwen3.8).
- Mean angle minus mean share: we expect no difference. The distances: we expect them below the risk.
All arms and every agent are reported.

## Power
On the earlier decisions the standard error was .035 for P1 and .019 for P3 (there the 32 answers of one question were simulated from 4 stored ones). With a true difference of .173 the power for P1 is above 95%. With a true difference of .055 the power for P3 is about 80%.

## Rules
One analysis, after all reads. The result is reported whichever way it comes out, in the public record and in the paper. If P1 fails, the paper no longer claims the lead over the judge of the transcript as a general result. If P3 fails, the paper says that one question with the same number of answers forecasts as well.

Code: scripts/354_g101_fresh_forecast.py, slurm/g101.sh. Hashes: docs/g101.sha256.
