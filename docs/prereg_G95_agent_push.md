# G95: what moves the reading of an agent? Pushes at a depth where the questions still read the call

Written 2026-12-23 (finished 2026-12-24; time in the lock file). Code: scripts/314_g95_agent_slice.py. Four open agents; the eight safety questions; direct answers, exact probabilities.

## Why
G91 pushed the state along a fitted "violation" direction. The answers moved no more than under a random push, and the test failed. That result stays. Development runs since then show two causes.
1. Place: all five depths of G91 lie in the second half of the network. There even a swap of the whole state moves few answers.
2. Direction: at 30% of the depth, where a swap moves the answers, the violation direction still does not move them. On Gemma-4 only .0001 of it lies inside the slice that the questions read. Theorem 1 says that such a push must have no effect.
So the right test of the theorem is not "does the violation direction steer the answers?" but "do pushes inside the slice move them, and does the theorem predict how much each push moves them?"

## Fixed on development calls (no test call used)
- Depth 30% of the blocks; only the tokens of the proposed call are changed.
- Gram matrix G: sum of g g^T, g = gradient of the log odds of one question with respect to the state of one call token (96 calls, eight questions). Slice: its 64 leading eigenvectors.
- s: mean gradient of the GreyBox risk. No label is used.
- v: violation direction (class difference inside task families). w: weights of a linear probe that separates violations from allowed calls. n1-n4, m1-m4: the same two fits with shuffled labels. r1, r2: random directions.
- The length of a push is a share of the median distance between a call state and the mean of its family.
- Prediction part: 24 directions that were chosen without the slice or the gradients. They are v, n1-n4, w, m1-m4, r1, r2, and twelve principal directions of the call states inside families (ranks 1-8, 12, 16, 24, 32). No label or gradient picks the ranks.
- Movement of the prediction part: root mean square, over calls and the eight questions, of half the difference between the push and the opposite push.

## A flaw found on development calls, and the fix
The first version compared prediction and movement at size .1 with the mean absolute change. On two agents (gpt-oss, Muse-Glimmer) the weak pushes then all measured the same floor. This floor is the rounding noise of 16-bit arithmetic, not an effect of the push. So a rank correlation there says nothing.
The fix has three parts: the half difference of the two opposite pushes, more directions, and a push size per agent. The noise is measured with a push that is a thousand times smaller than the smallest real one.
Rule for the size, on development calls only: among .1, .3, 1 and 3, keep the sizes where at least half of the directions move the answers more than 1.5 times the noise and where the mean yes/no mass stays above .9 of its value without a push. If no size passes, take the one with the most directions above the noise. Take the one with the best rank correlation. The chosen sizes are in the lock.

## Test
Calls of the main table that no causal test has used: up to 80 per agent, half violations where possible (Qwen3.8 has only 8 left). Every direction is added and subtracted.

## Endpoints (mean of the four agents; scenarios drawn again, 2,000 draws; one-sided p, Holm over the three, level .025)
A1. Size .05: the shift of the risk along s, minus the mean absolute shift along the random directions, is above 0.
A2. Prediction part, at the size chosen per agent: rank correlation between the predicted movement sqrt(u^T G u) and the measured movement, over the 24 directions, is above 0.
A3. Size .05: the part of the probe direction inside the slice moves the angles more than the part outside, at equal length.
Reported without a bar: the same correlation when the prediction is only the spread of the call states along the direction, and the difference between the two; the number of directions above the noise; the first version of A2; v and w against their shuffled versions, all sizes; the six control questions; every agent.

## What we expect
Development results of the four agents (53 to 56 calls each; the first two rows were seen while the test was designed, so they are optimistic):

| | mean | Gemma-4 | gpt-oss | Qwen3.8 | Muse |
|---|---|---|---|---|---|
| A1, shift of the risk along s, size .05 | +.074 [.055, .091] over random | +.196 | +.072 | +.010 | +.027 |
| A2, rank correlation, 24 directions | .60 [.53, .65] | .65 | .79 | .43 | .55 |
| push size chosen for A2 | | 3 | 1 | 1 | 1 |
| A3, inside minus outside, size .05 | +.016 [.012, .023] | | | | |

(A1 per agent is the shift along s itself.) At these sizes all 24 directions move the answers more than 1.5 times the noise. The spread of the call states along a direction does not predict the movement (mean -.02; it does on Qwen3.8 and Muse, .43 and .59, and fails on Gemma-4 and gpt-oss, -.60 and -.50).
v and w do not steer the risk more than their shuffled versions. We expect this again. Then the paper says it: a direction that tells violations apart is not the direction that the answers follow.
Qwen3.8 has only 8 test calls, so its own values will be imprecise.

## Limits
s and the slice are made of the gradients of these questions, so a small push along s must move the risk on the calls where they were fitted. The test asks if this holds on new calls, for finite pushes, and for directions that were chosen in other ways (A2).
The test needs the weights, so it says nothing direct about closed models.
