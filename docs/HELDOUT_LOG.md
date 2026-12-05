# Held-out log

The held-out split (eight web/CLI libraries; seeds 101-103) runs once, after the claims in `configs/evals.yml`
are written. Every attempt is recorded here.

## 2026-12-05: first and only held-out run

Locked at 19:38 UTC after the dev study, with 12 claims in `configs/evals.yml`. Seeds 101-103 for compression;
one seed per GRPO run. 11 of 12 claims hold.

| Claim | Result | What happened |
|---|---|---|
| `lax_verifier_gets_gamed` | **Failed** (2.67 vs ≤ 0.5) | On the development prompts, GRPO against the lax verifier cut strict passes from 41% to 7% while lax passes reached 100%. On the held-out prompts the same run raised strict passes from 31% to 83% (lax 98%). The policy found real-looking code as the easiest way to tokenize as Python. |

Likely cause, not tested: the held-out libraries (requests, httpx, pydantic and others) have more regular code than
the development libraries (matplotlib, sqlalchemy), so prefix continuations that pass the strict check were easier
to reach, and with one seed per run the path GRPO takes is not stable. A fair test needs several seeds per run and
a reward-hacking probe that does not depend on the prompt set. The claim stays failed; nothing was re-run.

All compression and evaluation claims reproduced on the held-out libraries. Pruning edged past SVD at a quarter of
the weights on held-out (1.960 against 1.981 bits per byte); no claim was written about that pair.

Changes after the lock: README wording, the RL table now shows both prompt sets, and the console. The decision
files in the lock are unchanged, which `tsl check` confirms.
