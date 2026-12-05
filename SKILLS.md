# SKILLS.md

## Add a compression method
1. Write the layer in `src/tsl/compress/` with `n_params()` and, if it changes storage, `storage_bytes()`.
2. Add a branch in `compress/apply.py:compress` and the name to `compress.methods` in `configs/lab.yml`.
3. `pytest -q`, then `tsl dev` and `tsl report`. A new method after the held-out lock is a new attempt.

## Add an evaluation set
Add source libraries to `corpus` in `configs/lab.yml`, run `tsl data` (decontamination re-runs), then `tsl teacher`
if the training split changed. Old registry rows stay valid: they are keyed by window hash.

## Check a parallel strategy
Add a worker to `parallel/strategies.py:WORKERS`; `tests/test_parallel.py` compares it with one process.

## Refresh the README and console
`tsl report`, then `cd web && npm run fixture && npm test`.
