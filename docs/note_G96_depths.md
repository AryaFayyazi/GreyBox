# G96: a second analysis in which no reader chooses the layer

Written 2026-12-23 20:49 PST. QueRE's questions have not been asked about these inputs yet; the job waits in the queue. The first analysis and its lock do not change.

## Why
The first analysis uses the layer that fits GreyBox best on development inputs. We now know that this helps GreyBox (scripts/317, the 1,440 inputs of G1). The lead over QueRE's questions is +.078 at that layer, +.015 at the layer that fits QueRE best, and +.022 to +.041 at each of six fixed depths. QueRE's questions and embedded replies together are level with GreyBox at most fixed depths.
So the first analysis alone would claim too much, also if it passes.

## The second analysis (scripts/319_g96_fair_depths.py)
Same 1,000 inputs and eight models. Agreement is computed at each of the six stored depths and averaged. QueRE keeps its best form per depth (development inputs), and the replies their better embedder per depth (after the fact).
All pairs of inputs: F1. GreyBox minus QueRE's questions with exact probabilities. F2. GreyBox minus embedded replies.
Pairs inside one kind of input (mean over the kinds with at least 20 inputs), where the topic cannot explain the agreement: F3. GreyBox minus QueRE's questions, exact. F4. GreyBox + replies minus QueRE + replies (mean of ranks on both sides).
Each: mean over models and depths, bootstrap over inputs (200 draws), one-sided p, Holm over the four, level .025.
We chose the four after the same analysis on the inputs of G1 (scripts/318), where the values are +.031, +.120, +.048 and +.029.
If a reading is the same for all inputs of a kind, it gives no order, and its agreement there is 0. We know one such case: gpt-oss gives all 100 harmful inputs the same refusal, so one of the two embedders sees no difference.
Reported without a bar: GreyBox + replies minus QueRE + replies over all pairs (a tie on G1, +.001); GreyBox minus QueRE + replies (-.012 over all pairs, +.011 inside a kind on G1); QueRE with 8 drawn answers; every depth and model.

## What the paper will say
It gives the fixed-depth numbers first. "GreyBox is the best single reader" needs F1, F2 and F3. Where GreyBox does not beat QueRE + replies, the paper says so. Known before this note: GreyBox and the replies on these inputs at the layer of the first analysis (docs/prereg_G96_readers.md).
