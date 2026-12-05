# 0001 Compare compressors at equal budgets, after equal healing

**Context.** Compression papers often compare methods at different sizes, or heal one method longer than another.

**Decision.** Budgets are fractions of the compressible linear parameters (attention and MLP weights). Quantised
methods keep every parameter, so they are compared on storage bytes; MPO+int8 at half the parameters lands at the
same bytes as int4. Every method gets the same 150 distillation steps, seeds and batches.

**Consequences.** Differences are about the representation, not the recipe. Healing length is one setting in
`configs/lab.yml` and can be swept.
