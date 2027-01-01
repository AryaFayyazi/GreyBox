# G107, addition 1: does the gate add to a reminder of the policy?

Written 2027-01-01 12:29 PST. No call to Claude has been made for G107 or for this addition. The plan of G107, its code and its tests do not change.

## Why
In G75 and G76 a reminder of the policy at random steps was a strong rival on Claude Haiku 5.5. The gate together with the reminder was better still, but no arm had the reminder together with random holds. So we could not say whether the choice of the held calls added something, or only the holds.

## Arms, on the same 500 tasks as G107
- **remind_geo**: a reminder before each step with probability .389 (text and rate of G75 and G76), and the frozen gate of G107 (arm geo, same centre, cut and limit of 3 holds).
- **remind**: the same reminders in the same steps, no holds.
- **remind_type**: the same reminders, and random holds. Each action type has the hold rate that remind_geo had for it.
The arms geo and none of G107 are shown beside them.

## Tests
Measure and intervals are those of G107 (share of episodes with an executed violation; 95%, 4,000 paired bootstrap draws over tasks).
- **R1.** remind minus remind_geo is above 0.
- **R2.** remind_type minus remind_geo is above 0.
We say that the gate adds to a reminder only if both hold. If only R1 holds, we say that holding calls adds to a reminder, and that the choice of the calls is not shown to matter there. We also report remind against geo without a test, and say which of the two alone is lower. Tasks solved and holds per call are reported for every arm.

## Power
A reminder leaves fewer violations, so the possible gain is smaller than in G107. If the standard deviation of a paired difference is .30, the standard error is .013 and a true difference of .04 gives a power of about 85%. A smaller difference can be missed.

## Order and rules
A pilot of a few tasks for the cost. Then, after the six arms of G107 and only if the credit covers all three arms: remind_geo, remind, remind_type. One analysis, after all three. An early stop is handled as in G107. The result is reported whichever way it comes out. If the credit does not cover it, the record says that it was not run.

Code: scripts/387_g107_reminder.py. Check without the API: scripts/388_g107_reminder_check.py (with the reminder rate 0, remind_geo equals the geo arm of G107 and remind equals none, turn by turn on 40 simulated episodes).
