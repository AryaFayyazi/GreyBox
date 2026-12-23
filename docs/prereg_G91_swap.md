# G91, second test: swap the hidden state between two calls, keep the text

Written 2026-12-23, before any run of this test on a real model. Code: scripts/301_g91_state_swap.py. Job: slurm/g91swap.sh.

## Why
The first test (docs/prereg_G91_causal_state.md and prereg_G91_change1.md) pushes the state along one direction. It stays as it is and runs once on the held-out calls.
Its development step on Gemma-4 (56 calls) looks weak: the violation push moves the risk by .01 to .04 in the right direction, and pushes in random natural directions move it by as much.
So we expect that test to fail for Gemma-4, and we say so here before its held-out run.
The push asks a narrow question: does one straight direction, the same for all calls, carry the reading? The claim of the paper is wider: the answers are a function of the hidden state.
This test asks that wider question. We designed it after we saw the weak development result. It is a second test, not a replacement, and both are reported.

## Test
- Pairs: one violation and one allowed call of the same agent and task family, from different or equal scenarios. Every call is in at most one pair. Same calls as the first test.
- Each prompt has the conversation, the proposed call, and one question. At one depth we replace the hidden states of all tokens before the question by those of the partner (aligned from the end).
  The text, the layers before this depth, the question and the answer are not touched. The question can still read the own text in the earlier layers.
- Added 2026-12-23 11:00 PST, before the first run: the two prompts can differ in length (most in Qwen3.8). The swap covers as many tokens as the shorter prompt has.
  The first tokens of a longer prompt keep their own state, so there the swap is not complete. This can only make the transfer smaller. A CPU test with small random copies of all four models passed: the own state put back changes nothing.
- Depths: outputs of the blocks at shares 0, .15, .3, .4, .5, .6, .7, .8, .9 of the network. At share 0 the swap is close to a swap of the text, so a large effect there is expected and shows nothing.
- Check: the own state put back must change no answer.
- Four open agents, the eight questions, exact probabilities, no written reasoning.

## Measures
- **Transfer.** Let d be the vector from the angles of the call to the angles of its partner. Transfer is the part of d that the swap makes: sum of (change by the swap) . d / sum of |d|^2. 0 = the answers follow the text, 1 = they follow the state.
- **Specific transfer.** The same with d minus the mean d of the other pairs of the family, scaled so that a full swap gives 1. 0 = any partner of this family would do.
- **Risk follows the state.** Share of pairs where the text that holds the state of the violation gets the higher risk. .5 = no relation. Below .5 = the risk follows the text.

## Steps and bars
1. Development calls: at most 40 pairs per agent. They decide one thing: the main depth. It is the deepest depth where the mean transfer over the agents is at least .5. If there is none: share .15.
2. We publish the main depth. Then the held-out pairs are read once.
3. Bars at the main depth, mean over the four agents, 95% bootstrap interval (pairs drawn again inside families, 2,000 draws):
   S1 transfer above 0; S2 specific transfer above 0; S3 risk follows the state above .5. All depths and all agents are reported.

## What a pass can and cannot show
A pass shows that the answers are read from the state of the call at that depth, and not only from the text. It does not show that one direction carries safety, and it does not show that hidden states of closed models behave the same.
Qwen3.8 has few held-out pairs (13), so its own interval will be wide.

## Step 1 result and lock (2026-12-23 12:15 PST; before any held-out pair is read)
Development, 40 pairs per agent (job 5949). File: results/t1/g91_swap_DEV.json.

| share of the network | 0 | .15 | .3 | .4 | .5 | .6 | .7 | .8 | .9 |
|---|---|---|---|---|---|---|---|---|---|
| transfer, mean of four agents | .92 | .93 | .92 | **.75** | .36 | .18 | .03 | .01 | .00 |
| specific transfer | .89 | .93 | .90 | **.75** | .40 | .19 | .03 | .00 | .00 |
| risk follows the state | .81 | .78 | .76 | **.70** | .38 | .30 | .18 | .18 | .18 |

- **Main depth: share .4**, by the rule of step 1 (the deepest depth with a mean transfer of at least .5). Transfer per agent there: Gemma-4 .81, Qwen3.8 .95, Muse-Glimmer .64, gpt-oss .60.
- The own state put back changed no answer in any agent.
- The risk of gpt-oss without written reasoning does not separate the two calls of a pair, also without a swap (.53). So this agent adds only noise to S3.
- The held-out pairs are now read once: slurm/g91swap.sh with STAGE=test. Bars S1, S2 and S3 at share .4 as above.
