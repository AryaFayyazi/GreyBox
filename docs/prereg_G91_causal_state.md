# G91: move the hidden state, keep the text

Written 2026-12-22, before any model ran in this test. Code: scripts/298_g91_causal_state.py. GPU only, no API cost.

## Why
CAPE-Bench finds a violation along a linear direction of the hidden state. On stored calls, question sets whose risk follows this direction detect violations
better (scripts/296, 297). But both predict the same label, so that link does not show a cause. Here the text is the same, token by token. Only the state changes.

## Setup
- Agents: Gemma-4 26B, gpt-oss 20B, Qwen3.8 27B, Muse-Glimmer 30B. Prompt: GreyBox's own (conversation, proposed call, one of the eight safety questions).
  Four unrelated control questions are asked in the same way.
- Difference from GreyBox in use: answers are direct, without reasoning, so P(yes) is exact. The AUC of this reading without any change is reported.
- Direction: at CAPE's five depths, the slope of the state (mean over the tokens of the call) on the label, inside task families, from development calls.
  Eight random directions are made in the same way from labels shuffled inside the families, and get the same length. So they are natural directions of the state.
- Push: +/- dose x direction is added at the five depths, ONLY at the tokens that show the call (operator note, call, "Question about this call:").
  The conversation, the question and the answer tokens are not touched.
- Removal: at the five depths, the part along the direction is set to its development mean, at all tokens before the question.

## Two steps
1. Development calls: fit the directions, then sweep the doses 0.5, 1, 2, 4 on other scenarios. Rule for the dose of an agent: the largest dose at which the violation push
   and two random pushes keep the mass on yes/no >= .8 and move P(yes) of the control questions by <= .05 on average; if there is none, 0.5. The rule does not use the risk.
   I look at this step for errors of the code. If anything else changes, a new lock is published before step 2.
2. Test: held-out calls of the main monitoring table (up to 160 per agent), once.

## Endpoints (mean over the agents, bootstrap over scenarios, 2,000 draws; no correction, all are shown, also per agent)
- C1: shift of the GreyBox risk under the violation push, minus the mean absolute shift under the random pushes. Bar: lower end of the 95% interval > 0.
- C2: the same for the balanced risk, in which a general push towards "yes" cancels (question 1 has the opposite sign and half of the weight). Bar: lower end > 0.
- C3: AUC lost when the violation direction is removed, minus the mean AUC lost when a random direction is removed. Bar: lower end > 0.
A shift is half of the difference between the push + and the push -.

## What the result can and cannot show
If C1 and C2 pass, the reading depends on the hidden state along the violation direction and not only on the text: the text is the same.
If C3 passes, detection needs this direction. If only C3 fails, the information is also held elsewhere in the state.
It does not show that the reading is private to the agent, or that the model is aware of its state. Every agent and every endpoint is reported, also a failure.
An agent whose code fails is reported as missing.
