---
name: heavy-compute-on-kaggle
description: Run heavy computation on private Kaggle notebooks, not locally — the user's machine crashes under load
metadata:
  type: feedback
---
Run heavy compute (solvers, searches, long optimizations, large simulations, official DQI verifier) in PRIVATE Kaggle notebooks, not on the local machine. Locally only light work: editing, tiny tests, reading results, single-process final checks (chem/invsqrt official verifier).

**Why:** 2026-11-25 the user reported "cpu is crashing, use kaggle" — parallel agent solver runs pushed load average to ~10 on a 12-core / 15 GB machine shared with browsers and an IDE.
**How to apply:** tell every new agent this rule in its prompt; private kernels only (is_private true, neutral titles, no AI mentions), never publish. See [[no-push-without-asking]] and [[quantum-competition-context]].
