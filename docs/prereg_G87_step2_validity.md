# G87: rule for models that do not answer yes or no

Written 2026-12-23 00:13 PST, while the models still run. We have seen the yes/no mass of the first five models. We have not computed any agreement of a changed model, on any split.

GreyBox reads yes/no answers. A model that does not give them cannot be read in this way. The Qwen2.5 maths model has a median mass of .10 on yes and no (the others so far: .89 to 1.00).
Rule: a variant with a median yes/no mass below .5 on the development inputs is not in the main numbers of step 2. It is reported in its own row with its mass and its result.
The rule uses only the mass. It does not use the hidden states or the agreement. The final measure, endpoints and bars follow after the development step, before the test inputs are analyzed.
