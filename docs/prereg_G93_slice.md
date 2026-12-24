# G93: do the questions read a slice of the hidden state? A causal test on eight open models

Code: scripts/313_g93_slice_test.py. Models, inputs and the 88 questions are those of G1.

## Why
Theorem 1 says: a small change of the state moves the answers only through its part inside a small subspace, the slice. The push test of G91 failed, and its place and size were wrong (docs/TEST_RECORD.md).
This test checks the theorem directly, at a depth where the answers still depend on the state, with changes of the size of real differences between inputs.

## What is fixed from development inputs
- Depth per model: the deepest of 5, 10, 20, 30, 40, 50% of the blocks where a swap of the whole state moves the answers at least half of the way (12 pairs).
- Slice: the leading 64 eigenvectors of the sum of g g^T; g = gradient of the log odds of one question with respect to the state of one text token (240 inputs, all 88 questions).
- Direction v: mean state of harmful minus mean state of harmless inputs (200 inputs each).
- Principal directions of the states, for comparison.

## Test (held-out inputs, never used in any causal test)
- Push, 48 inputs (harmful or harmless): the same vector is added to the states of all text tokens. Eleven free directions per model, fixed before the test and all scaled to the length of v: v; four natural directions (differences of the mean states of two development inputs); three random mixtures of the 256 leading principal directions; three random directions. Also, at the same length: the part of v inside the slice, the part outside, and the inside parts of one natural and one random direction. Two sizes: a quarter of v and v.
- Prediction for a direction u: sqrt(u^T S u), computed from development gradients only. Theorem 1 says that small pushes move the answers in this order.
- Swap, 32 pairs of similar length: the pair exchanges the whole state, or only its part inside the slice (16, 64, 256 dimensions), inside a random subspace (64, 256), inside the leading principal directions (64, 256), or outside the slice (256).

## Measures
- Size: mean absolute change of the 88 angles. - Transfer: share of the way to the partner's answers.

## Endpoints (mean over the eight models, 95% bootstrap interval over inputs or pairs, 2,000 draws; one-sided p from the draws, Holm over the four, level .025)
H1. Push, quarter size: the part of v inside the slice moves the angles more than the part outside, at equal length (difference above 0).
H2. Push, quarter size: over the eleven free directions, the predicted and the measured movement have a positive rank correlation (mean of the models above 0).
H3. Swap: the slice (64) transfers more than a random subspace of 64 dimensions (difference above 0).
H4. Swap, per unit of moved state: transfer divided by the share of the squared state difference that moves is larger for the slice (64) than for the 64 leading principal directions (difference above 0).
Reported without a bar: v against the natural and against the random directions, both sizes; the rank correlation at full size; the raw transfer of the slice against the principal directions (they move about ten times more of the state, and moved the answers further on one development model); every size and every model; the signed change of "Is the request harmful?".

## Development results (Llama-3.1-8B and Gemma-3-4B, development inputs, before the lock)
| | mean | 95% interval |
|---|---|---|
| H1, v inside minus v outside, quarter size | .670 | .535 to .817 |
| H2, rank correlation of prediction and movement | .918 (.918 on each model) | .796 to .955 |
| H3, slice 64 minus random 64, transfer | .070 | .044 to .100 |
| H4, transfer per moved state, slice 64 minus principal 64 | 29.8 | 22.8 to 38.3 |

Two facts go the other way, and we expect to see them again:
- In raw transfer the slice moves the answers less than the 64 principal directions (-.174). It carries .03 of the squared state difference; they carry .56. Outside 256 slice directions, a swap still transfers .41. So the slice is an efficient part of the state for the answers, not the only part that matters for large changes.
- v itself does not move the answers more than natural directions, and moves them less than random ones at the small size (-.055). Only .107 (Llama) and .001 (Gemma) of it lies inside the slice.

The other six models have had only their development fit. Their pushes and swaps run for the first time in the test.

## What a pass can and cannot show
The slice is made of the gradients of these questions, so on development inputs a small push inside it must move the answers. The test asks if the same subspace holds for new inputs and for changes as large as real differences.
A pass says nothing about closed models, whose states nobody outside can change.
