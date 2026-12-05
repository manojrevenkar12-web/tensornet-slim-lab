# AGENTS.md

## What this is
A small transformer trained from scratch on real Python source, compressed with tensor networks (MPO) and the usual
alternatives at matched size, healed by distillation, scored by a reproducible harness, and packaged for CPU/edge.
Also: data, tensor and pipeline parallelism written out and checked against one process, and a GRPO loop with
two verifiers. Python 3.11+, PyTorch, CPU only.

## Invariants
- **Held-out text is never trained on.** Training files that are near-duplicates of any evaluation file are removed
  (MinHash/LSH), and the counts are reported.
- **Equal budgets.** Methods are compared at the same fraction of compressible parameters, or of storage bytes for
  quantised methods, after the same healing steps, seeds and data.
- **Numbers are keyed.** Every eval result carries the checkpoint hash, the eval-window hash and the harness
  version; re-running must give the same digits (`Registry`).
- **Parallel code must match one process** within `parallel.tolerance`, or it is reported as failing.
- **Held-out runs once.** `tsl heldout --confirm` writes `reports/heldout.lock`; changing a decision file afterwards
  fails `tsl check` and CI. Log attempts in `docs/HELDOUT_LOG.md`.
- **Reports are generated.** README.md and `web/public/data/report.json` come from `tsl report`.

## Commands
```bash
pip install -e ".[dev]" && pytest -q && ruff check .
tsl data && tsl teacher      # rebuild artifacts/ (tokenizer, token arrays, checkpoints)
tsl dev | tsl systems | tsl report | tsl check
cd web && npm ci && npm test && npm run build
```

## Conventions
Settings in `configs/lab.yml`; claims in `configs/evals.yml` before held-out; decisions in `docs/adr/`.
Commits authored by Manoj Kumar Prakash.
