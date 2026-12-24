# G96: is GreyBox the best reader of a closed model on new inputs?

Written 2026-12-23 19:45 PST, before QueRE's questions are asked about any of these inputs. Code: scripts/316_g96_readers_fresh.py.

## Claim
A reader sends an input to the model itself and uses only what comes back. Among the readers that we have, GreyBox gives the best estimate of the distances between hidden states.
A map from open models is not a reader: it never contacts the closed model. It fits the overall layout better (.81 against .61, docs/TEST_RECORD.md). This test does not change that.

## What is known
On the 1,440 inputs of G1 (scripts/315, a summary written after the single tests): GreyBox .612, QueRE .534, QueRE + replies .534, embedded replies .346. GreyBox is behind QueRE on Phi-4 mini and behind the combination on Gemma-3.
On the 1,000 inputs used here, the values of GreyBox (.49 with exact probabilities) and of the replies are known. The values of QueRE and of the combination are not.

## Test
- Inputs: the 1,000 inputs of G6, 400 of them of kinds for which the 88 questions were not written. Eight open models, G1's layer of each model, cosine distances of the hidden states as truth. Agreement = Spearman correlation over all pairs.
- GreyBox: 88 questions, 8 answers drawn from the stored probability (written answers give the same agreement, results/t1/checks/real_answers.json).
- QueRE: its 50 questions with a greedy reply in the context, exact probabilities, and the best of four forms on development inputs.
- Embedded replies: 8 replies per input, mean embedding, the better of two strong embedders per model, chosen after the fact.
- Combination: mean of the ranks of the last two.

## Endpoints
GreyBox minus QueRE, minus the replies, and minus the combination: mean over the eight models, bootstrap over inputs (300 draws), one-sided p from the draws, Holm over the three, level .025.
The claim holds on new inputs if all three pass. If one fails, the paper limits the claim to the kinds of input that pass and gives the number. Every model is reported.
