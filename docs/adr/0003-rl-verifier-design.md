# 0003 Two verifiers, to make reward hacking visible

**Context.** A reward that only checks "does it tokenize as Python" is satisfied by whitespace, newlines and
comments.

**Decision.** Train GRPO twice: once with the lax verifier, once with a strict one (balanced brackets, at least a
few name or number tokens). Score both policies with both verifiers and with a "trivial output" rate.

**Consequences.** The lax run shows how a policy games a weak check; the strict run shows the fix. Neither is a
claim about code quality beyond those checks.
