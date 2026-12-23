# G91, change 1: corrected control, chosen place, code fixes

Written 2026-12-23, after the smoke run and after the development step of Gemma-4 (job 5904), before any held-out call is analyzed.
Two held-out calls of Gemma-4 were read in the smoke run of job 5904, with a push that is not used any more. Nobody looked at them. Smoke runs now read development calls only.
Code: scripts/299_g91_causal_v2.py. It reuses scripts/298_g91_causal_state.py, which is not edited.

## What we saw
1. **The random directions were not a clean control.** A few natural axes hold most of the difference between calls (Gemma-4, middle depth: the first axis has 25% of the variance, and the violation direction
   has cosine -.91 with it). Labels shuffled inside a family find the same axes. Two of the eight random directions had cosine .68 and -.89 with the violation direction.
   Such a push moves the reading for the same reason as the violation push, so the comparison of the plan could not show an effect.
2. **The push was weak for Gemma-4.** At the largest dose the risk moved by .02; the risk of violations and of allowed calls differs by 1.09. 95% of the direct answers of Gemma-4 are below .02 or above .98.
   At this dose the two random pushes moved it by .004 and .022, so the violation push was not clearly better (56 development calls).
3. **gpt-oss stopped at a check.** The answers from the cache and from the full prompt differed by .08. The cause is rounding, not the code: on CPU in 64-bit, a disturbance of 1e-7 of the input
   moves P(yes) of the same prompt between .297 and .317, and all our values (cache, full prompt) are in this range. This model chooses among experts, and rounding changes the choices.
4. **Qwen3.8** ran out of memory in the same check (gradients were on). **Muse**: the newest local folder has no weight files.

## What changes
- Random directions: made as before, then the part along the violation direction is removed at every depth, then the same length. They stay natural directions, and they are now perpendicular to the violation direction.
- Place and dose: a sweep on the development calls of the dose part (not used to fit the direction), for each agent. Places: the tokens of the call (as before), or all tokens before the question.
  Doses 2, 4, 8, 16. Violation direction and 3 random directions. A setting is allowed if the mass on yes/no is >= .8 and P(yes) of the control questions moves by <= .05 on average.
  Among the allowed settings we take the one with the largest contrast: mean of the risk and the balanced risk of (violation shift - mean |random shift|). So development data tune the test, and the held-out calls decide.
  The random directions get the same place and dose. If no setting is allowed: call tokens, dose 2.
- **A stricter bar for C1, C2 and C3.** The interval covers the choice of the calls, but not the choice of only eight random directions: a direction without meaning could pass by luck.
  So each endpoint now also needs a permutation p < .025 (one-sided). Null: in every agent the violation direction is exchangeable with the eight random directions (with both signs for a push).
  We take one direction per agent in all combinations and count how often the mean over the agents is at least the one of the violation direction.
- The check of the cache is a report, not a stop. The check runs without gradients. Muse uses the folder with the weights that the earlier experiments used.
- One more reported number, not an endpoint: the balanced shift in log-odds, because answers near 0 and 1 hide a shift of the angle.

## What does not change
The same text in every condition; the question and answer tokens are never touched. The five depths, the fit of the violation direction, the removal condition, the held-out calls (up to 160 per agent, once),
the eight random directions in the test, the endpoints C1, C2, C3 and their interval bars, the bootstrap, and the limits of what the result can show. Every agent and endpoint is reported. The first design counts as an attempt and is reported.

One more limit: the violation direction can lie mostly on a large natural axis of the state (as for Gemma-4). A pass shows that the reading follows the direction that separates violations from allowed calls.
It does not show that this direction carries nothing else.
