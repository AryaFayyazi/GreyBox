# G91, first causal test: one development call of gpt-oss is left out

Written 2026-12-23 11:40 PST, before the sweep of gpt-oss and before any held-out call is read.
The fit stage of gpt-oss stopped at an error (job 5937). In one of its 792 fit calls an earlier turn has visible text and reasoning next to a tool call. The chat template of the model refuses this.
None of the 56 sweep calls and none of the 160 held-out calls has this. The fit runs again without the one call. scripts/299 is not edited; scripts/302_g91_gptoss_dev.py calls it.
The places, doses, choice rule, held-out calls and bars do not change. The state-swap test does not use this call.
