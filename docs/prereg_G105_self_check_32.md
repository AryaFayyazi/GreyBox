# G105: as many answers for the self-check question as for GreyBox

Written 2026-12-26 08:05 PST, after the analysis of G104 and before any of the new answers exists.

**Why.** On the exact twins of G104, GreyBox (eight questions, four answers each) ranks 89.9% of the pairs correctly and the agent's own one question 80.0%. But the one question had 4 answers and GreyBox had 32. With 4 answers in total the two are level (.792 and .800; `results/t1/checks/g104_robustness.json`). So G104 does not show whether the questions or the number of answers make the difference.

**Test.** The same 455 pairs, agents, prompts and sampling settings as in G104. The agent answers question 1 with 32 new answers in both versions. GreyBox keeps its stored 32 answers. Nothing else is read again.

**Endpoint (one).** Pair accuracy of GreyBox minus pair accuracy of the self-check with 32 answers, mean of the two agents, 4,000 draws over scenarios. It holds if the 95% interval is above 0.

**Reported in any case.** Each agent, each family, ties, the self-check with 32 answers against the judge, task families as the unit, and written tokens.

**What we write.** If it holds: the eight questions separate the twins better than one question at the same number of answers. If the interval includes 0: the lead over the self-check in G104 comes at least in part from more answers, and the paper compares at equal numbers. If it is below 0: one question is better, and we say so.

**Rules.** One read, one analysis, after a trial run on two pairs per agent that goes to its own files.
