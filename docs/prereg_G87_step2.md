# G87, step 2: final measure, endpoints and bars

Written 2026-12-23 13:29 PST, after the development step and before any analysis of the 1,440 test inputs. The hidden states, answers and replies for the test inputs are stored, but we have computed no agreement on them.
Code: scripts/300_g87_step2.py (split=test draws=500). It runs once.

## What changed after we saw the development inputs
The first measure held fixed the original's hidden distances, the original's distances under the same method, and whether two inputs are of one kind. On development inputs, an embedder that reads only the input text got a clear score under it. The input never changes, so that score is wrong: the measure let the text in. We made two corrections after we saw this:
1. The distances of the input text under two text embedders are held fixed as well.
2. The mean of every pair of input kinds is removed (before: one indicator for "same kind").
A third text embedder on the input text is the negative control. A sound measure gives it about 0.

## Measure
Tracking of a method for a changed model = partial correlation, over pairs of test inputs, of the ranks of the method's distances and the ranks of the changed model's hidden distances (the original's G1 layer), given the original's hidden distances, the original's distances under the same method, the two text embedders, and the pair of kinds.
GreyBox: 88 questions, 8 sampled answers, mean over 5 draws. Replies: mean of 8 sampled replies, two embedders. Intervals: bootstrap over inputs, 500 draws, 95%. The changed models are fixed; the intervals do not cover the choice of models.

## Models
Main: the 11 changed models with a median yes/no mass of at least .5 on development inputs (rule of 2026-12-23 00:13): llama_code, llama_uncensored, llama_abl_refusal, llama_abl_film, llama_abl_random, qwen25_base, qwen25_abl_refusal, qwen25_abl_film, qwen25_abl_random, qwen3_guard, olmo3_sft.
Reported apart, with their mass: llama_base .12, llama_r1 .00, qwen25_math .10, qwen25_r1 .00, qwen3_base .06, mistral_base .06.

## Endpoints (each: the 95% interval is above 0; the test passes if all three hold)
- E1: mean tracking of GreyBox over the 11 main models.
- E2: mean of (tracking of the model's own hidden states minus tracking of the hidden states of the other main variants of the same original), over the main models that have another main variant. This replaces the pairing test of the first plan; it asks the same question and gives an interval.
- E3: mean tracking of GreyBox when the distances of both reply embedders (original and changed model) are held fixed as well.

## Reported, with no bar
The negative control; GreyBox against each reply embedder and against the better one per model; the tracking with 2, 4, 16, 32 answers and with exact probabilities; the replies with 1, 2, 4 replies; every model on its own.

## Development values (1,000 inputs, 200 draws), so that a reader can compare
| | mean tracking |
|---|---|
| GreyBox, 8 answers | .044 [.033, .053] |
| GreyBox, 32 answers | .057 [.044, .068] |
| GreyBox, exact probabilities | .074 [.060, .086] |
| 8 replies, mpnet | .042 [.033, .051] |
| 8 replies, Qwen3-Embedding | .025 [.012, .039] |
| Input text only (negative control) | .005 [-.001, .011] |
| E2 own minus other states | .039 [.028, .051] |
| E3 GreyBox given the replies | .044 [.033, .053] |

With 8 answers GreyBox ties with the replies (difference to mpnet .003 [-.014, .018]). If the better embedder is chosen for each model after the fact, the replies are ahead by .016 [-.002, .033]. The code fine-tune of Llama does not track on development inputs (-.031). We expect a small effect, a tie with the replies at 8 answers, and an own part that the replies do not hold.
A claim that GreyBox beats the replies at equal cost is not part of this test.

## Where the models ran
Eight model runs were on a second server (docs/note_second_server.md): mistral_base, olmo3_sft, qwen3_guard, qwen3_base, llama_r1, and the originals of Mistral, OLMo-3 and Qwen3. All others ran on the first server.
