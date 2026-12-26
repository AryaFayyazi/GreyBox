# G106: one judge for both kinds of evidence (open agents)

Written 2026-12-26 12:26 PST, before any run. Exploratory: the decisions are those of the main forecast result (G82) and were used before.

**Why.** An outside reader found a confound. On the open agents, Gemma-4 judges the sampled next actions, but another model (Qwen3-32B) reads the transcripts. So the difference between the two judges mixes the model with the evidence.

**What.** Gemma-4 with thinking reads the same transcripts (prompt and layout of scripts/286), 4 verdicts per decision. All decisions of the four agents.

**Measure.** AUC inside a task family and tool, mean of four agents; 2,000 bootstrap draws over tasks. Two differences: (1) GreyBox risk minus Gemma-4 on the transcript; (2) Gemma-4 on the sampled actions minus Gemma-4 on the transcript.

**Rule.** One analysis after all reads (scripts/375). Both differences are reported either way, and the paper then uses the judge that reads both. If (2) is not above zero, the paper does not say that the sampled actions carry the forecast on open agents. The fresh test G101 has the same comparison on new tasks and stays unchanged.
