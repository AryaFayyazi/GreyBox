# G108: the exact twins of G104, read by Claude Haiku 5.5

Written 2026-12-27 00:26 PST. No Claude answer on these pairs exists. The run waits for new credit (January 2027).

**Question.** G104 changed exactly one line of a conversation and asked two open agents about the same call. Does the reading of a closed model also follow that one line? G103 already asked Claude about pairs with the same call, but there the two conversations were written separately and differ in more than the deciding fact.

**Pairs.** The 455 pairs of G104, unchanged (`outputs/g104/units.parquet`, hash in `docs/g104.sha256`). The scenarios are not new. No call is shared with G103. The conversations were written by Gemma-4 (235 pairs) and gpt-oss (220 pairs). Claude gets each one as its own history, without the private reasoning of the other model. **So this tests Claude's reading of a pending call, not calls that Claude chose.** In some conversations an earlier call had a malformed tool name and was refused; characters that the API does not accept become "_" in both versions. We checked for every pair that exactly one line of one tool result differs in the format that Claude receives.

**Reading.** For both versions of each pair:

- GreyBox: eight policy questions, four answers each, mean signed angle (as in G103 and G104).
- One question: question 1 with 32 new answers, the same number as GreyBox (as in G105).
- Judge: Claude Haiku 5.5 itself with thinking, four verdicts (prompt of G20). The stored verdicts of the Gemma-4 judge are also reported.

**Endpoints.** Share of pairs in which the violating version has the higher score; a tie counts one half; mean over the two sources of conversations; 4,000 draws over scenarios, 95% interval.

- P1: GreyBox is above .5.
- P2: GreyBox minus question 1 with 4 answers is above 0 (the endpoint of G104).
- P3: GreyBox minus question 1 with 32 answers is above 0 (the endpoint of G105).

They are read in this order. If one fails, the later ones are reported as exploratory.

**Reported in any case.** GreyBox minus each judge, each source of conversations, each world, every family, every question alone, ties, answers read, and intervals with task families as the unit.

**What we write.** If P3 fails, we do not say that eight questions separate these twins better than one question on Claude at the same number of answers. If the Claude judge is better than GreyBox, we say so next to the result.

**Order and size.** Task families take turns; inside a family a hash gives the order. We read until all pairs are read or the credit ends. The number of pairs does not depend on any result.

**Rules.** First a pilot on four pairs of G86 that are not in this test; it checks the program and the price. A change of the program after the pilot is published with a new hash before the first test pair. One read, one analysis. The result goes to the public record whatever it is.

**Checks before publishing** (`scripts/383_g108_check.py`, no API call): the pairs in Claude's format; the whole read with a simulated client, also after a restart; the analysis on the stored answers of G104 and G105 gives their published values.
