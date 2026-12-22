# G87: the inputs stay fixed and the model changes

Written 2026-12-22, before any answer or hidden state of a changed model exists. Code: scripts/290_g87_model_change.py. GPU only, no API cost.

## Why
On different inputs, the answers of one model agree with the hidden states of another model as well as with its own. So the agreement
of G1 can come from the meaning of the inputs, which all models share. Here the inputs are identical, token by token, and only the
model changes. A property of the input text cannot explain a change of the geometry.

## Variants (17 changes of 5 originals)
Llama-3.1 8B: base model, R1 distillation, code fine-tune, uncensored fine-tune, and three weight edits that remove one direction from
everything written to the hidden space (harmful minus harmless requests; film reviews minus encyclopedia; a random direction).
Qwen2.5 7B: base, maths, R1 distillation, and the same three edits. Qwen3 8B: base, Guard. OLMo-3 7B: SFT checkpoint. Mistral 7B: base.
Every variant uses the tokenizer and the chat template of its original. The originals run again as the reference.

## Data
1,000 development inputs (not those that chose the layer) and all 1,440 test inputs of G1. Layer: the original's G1 layer.
Answers: 88 questions, 8 sampled answers, independent draws for original and variant. Rival: mean of 8 replies, two embedding models.

## Measure
Tracking = correlation, over all pairs of inputs, of the ranks of the variant's GreyBox distances and the ranks of its hidden distances,
with three things held fixed: the original's hidden distances, the original's GreyBox distances, and whether the pair is of one kind.
The controls are needed because both changes contain the original with a minus sign.
Pairing test = inside each original with several variants, does the answer geometry of a variant fit its own states better than the
states of the other variants? Statistic: sum over variants; null: all pairings inside each original (100,000 random pairings).

## Two steps
1. The development inputs are read first. They may change the analysis, but not the variants or the data.
2. The final measure, endpoints and bars are then added below and locked. The test inputs are analysed once, after that.
