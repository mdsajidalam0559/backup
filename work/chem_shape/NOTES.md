# chem_shape: cheaper DF-THC table shape for dfthcsos (high-risk attempt, user-approved "go big")

Baseline v22 (submitted, 33.28874): (9,127,46) brot 7, Q 405, T 13,108 = 2 x 3,304 + 6,500, lam 46.91426560939,
cost 249,055,638.411 (official verifier, both salts). Gold ~ -3% chemistry; top-5 ~ -6%.

## CHECKPOINT (Kaggle kernels)
| when | account | kernel ref | what | status | GPU-h |
|---|---|---|---|---|---|
| 2026-11-27 13:42 UTC | afshanperween | afshanperween/qcc-shape-s1 v1 | Stage 1: split 9->18 groups from 12.084 parent, (18,63,26) GPU0 / (18,63,34) GPU1, 11,500 s L-BFGS each (fp32 direct, fp64 last 25%) | COMPLETE ~17:05 UTC; outputs in runs/s1/ | ~3.25 (one T4x2 session, 11,540 s of refine) |

GPU-h spent this attempt: ~3.3 T4-h session time (teammate account), within the Stage 1 cap of 4.

## NEXT STEP
STOPPED at GATE 1 (fail). Nothing to resume. Do not spend more GPU on many-small-group shapes from the ThemBones parent.
If this is reopened, the only untested idea with a real chance is a genuinely better fitting method (ThemBones' own FS
fit race, not shipped) — not another warm-start transform.

## Log

### Stage 0 (2026-11-27, CPU, local) -- payoff sweep, official heuristic_costs
Scripts: `stage0/sweep.py` (reproduces v22: T 13,108, Q 405, 249,055,638.411 [check vs official JSON: exact]),
`stage0/by_r.py`, `stage0/natural.py`; outputs `*.out`.
Loader model (estimated): L = L_ref - 15*(77 - HB), HB = ceil((76+R*B)/16); slope measured 1.0 Toffoli/block/loader
(loaderlab_10bit A=1219/934/791 -> 267/249/240). L_ref 3304 = goodpjw dead-word level (not buildable by us for a new
table today), 3395 = pub33 chain level, 3468 = ThemBones port4 level (our port reproduces their k2 = 223).

Key finding (NEW, not in earlier sweeps, which only looked at R <= 11):
- The heuristic inner prep is ~ R*C*ceil((B+1)/16) (QROAM k2 = 4 everywhere), so at EQUAL vectors (R*B) and terms
  (R*C) the cost falls with more, smaller groups. Block-maximal B = 16m-1 (47, 63, 79, ...) is best.
- B <= 64 also drops the inner word width b2 = ceil(log2 B)+11 from 18 to 17 -> inner temporary qubits -15 -> Q 390
  (B=64) / 387 (B<=63) instead of 405.
- Loader qubit cap: ThemBones/goodpjw loaders sit at 128 qubits with 77 high blocks, and loader width grows ~1
  qubit per block (A=934: 108 q, A=1219: 126 q in our compiler). So keep HB <= 77 (R*B <= 1156).

Payoff vs v22 (estimated; official heuristic + loader model; lam held at 46.9143, a new fit moves it by ~+-0.05%):
| shape | vectors | terms | L3304 | L3395 | L3468 | T | Q | HB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (9,127,46) v22 | 1143 | 414 | 0.00% | +1.39% | +2.50% | 13108 | 405 | 77 |
| (10,108,42) old lead | 1080 | 420 | -4.01% | -2.62% | -1.51% | | 405 | 73 |
| (13,88,32) | 1144 | 416 | -6.81% | | -4.31% | | 405 | 77 |
| (15,77,28) | 1155 | 420 | -9.98% | | -7.48% | 11800 | 405 | 77 |
| (16,72,26) | 1152 | 416 | -10.23% | | -7.73% | 11767 | 405 | 77 |
| (18,63,23) | 1134 | 414 | -17.85% | -16.52% | -15.46% | 11269 | 387 | 76 |
| (18,63,26) | 1134 | 468 | -15.44% | -14.11% | -13.04% | 11540 | 389 | 76 |
| (18,64,23) | 1152 | 414 | -13.88% | -12.54% | -11.47% | 11723 | 390 | 77 |
| (24,47,17) | 1128 | 408 | -21.31% | -19.99% | -18.92% | 10794 | 387 | 76 |
brot 6 / brot 8: brot 8 >= +16% (loaders 8-bit); brot 6 looks -30% but its rounding noise (~4x brot 7) exceeds
the whole 400 mHa^2 budget -> excluded.

Expressivity caveat (the real risk): at equal R*B and R*C, merging groups is always at least as expressive as
splitting (a split's terms lie in the merged span), so many-small-group shapes are WEAKER per vector/term; the
cost saving comes exactly from fewer weights (R*B*C: 52,578 -> 26,082 at (18,63,23)). v22 table facts: groups
specialise (each group's vectors are dominated by only 38-62 of 76 orbitals; median participation 2.67), so B < 76
is not excluded a priori.

GATE 0: PASS (estimated). Many shapes are >= 2.5% cheaper even with ThemBones-level loaders (L3468), which our
port reproduces and which run at HB <= 77 = the port's tested scale. The decisive unknown is accuracy (parent
<= ~12.2 mHa continuous). Decision: go to Stage 1, starting with a cheap CPU split test (9 -> 18 groups) from the
12.084 mHa polished ThemBones parent (`runs/tm_chem7fit/ref_9_127_46/final_9_127_46.npz`).

### Stage 1 (2026-11-27) -- new warm start: split groups (CPU probes, then GPU)
Scripts `split/split.py` (balanced spectral split of each group's vectors, affinity (WW^T)^2 [+overlap], exact
rank-C weight sweeps, L-BFGS via grow_prune.Refiner), `split/dup.py` (duplicate group, deal term columns, OBS prune).
Parent: `runs/tm_chem7fit/ref_9_127_46/final_9_127_46.npz` (12.084 mHa, measured on our metric).
CPU probes (measured, exact error after weight sweeps, before any vector optimisation):
- split 9->18, (18,64,23): cross-terms dropped 3,202-5,582 mHa; after exact sweeps g2 affinity 707.8 (6 sweeps),
  g2o 898, overlap-weighted 1,338, random 1,578; C=46 per piece still 967 -> the loss is the span restriction, not
  the term count. Within-group weight Gram is dense (|offdiag G| = 20x diag): the Coulomb cross-orbital coupling
  lives inside groups, so a vector partition cuts it.
- duplicate+prune (18,64,23): 591.9 after sweeps (8 OBS stages 127->64).
- BUT vector optimisation recovers fast: split g2 (18,64,23) L-BFGS fp64 CPU 3 thr: 708 -> 96.0 (319 evals) ->
  73.8 (584) -> 59.0 (1,065) -> 52.8 (1,544) -> 49.9 (1,967) -> 47.9 (2,400) -> 46.1 (2,882) -> 44.1 (3,784)
  -> 43.7 (3,999, end of 900 s). Decelerating: ~-19%/doubling early, ~-12%/doubling at 2-4k evals. Naive
  extrapolation to ~250k GPU evals: ~20-30 mHa for C=23 (estimate). (GPU T4 does ~20 evals/s fp64 -> ~250k evals in 3.5 h.)
Decision: run the GPU test (s1) with C bracket 26 / 34 at B=63 (cost -15.4%/-13.0% and -10.4%/-8.0% at L3304/L3468).
- Controls at (18,64,23), CPU fp64, 900 s each (measured):
  dup+prune start: 583 (after sweep) -> 73.1 (480 evals) -> 58.4 (957) -> 51.1 (1,704) -> 47.9 (2,446) -> 43.9 (3,783)
  = same curve as the split start (43.7 @ 3,999).
  from scratch (sparse localized seed, grow_prune): 3,790 -> 225 (360) -> 105 (2,279) -> 90.1 (4,418).
  So the warm start is worth ~2x at equal evals, but split vs dup does not matter.
- CPU continuation of the split (18,64,23) (resume refined.npz, L-BFGS history restarted), cumulative evals:
  43.7 (4.0k) -> 41.0 (4.9k) -> 39.6 (5.8k) -> 38.6 (6.7k) -> 37.9 (7.6k) -> 37.2 (8.5k) -> 36.6 (9.3k) -> 36.1 (10.2k)
  -> 35.6 (11.1k) -> 35.3 (12.1k). Local exponent d ln e / d ln n ~ -0.165 (constant 6k-12k); power-law
  extrapolation to ~250k evals: ~21 mHa (estimate, optimistic if it decelerates). C=23 is far from 12.2.

### Stage 1 GPU result (afshanperween/qcc-shape-s1, T4x2, measured on our metric = exact Frobenius error of Ms)
| job | 37k evals | ~70k | ~105k | final (fp64 tail) | cost vs v22 (L3304 / L3468) |
|---|---:|---:|---:|---:|---:|
| (18,63,26) | 27.74 | 26.44 | 25.97 | **25.973** (308k evals) | -15.4% / -13.0% |
| (18,63,34) | 24.24 | 22.99 | 22.40 | **22.314** (276k evals) | -10.4% / -8.0% |
- Both runs CONVERGED to a basin by ~3,400-3,800 s: fp32 L-BFGS stalled (stop on no progress), and the fp64 tail
  (~46k / ~36k evals) moved the error by < 0.001 mHa. So these are local floors, not budget limits.
  (Script inefficiency noted: after the fp32 stall the chunk loop re-launched tiny L-BFGS runs until the fp64 phase;
  harmless for the result, wasted ~1.6 h of the session.)
- Trend vs group size, same warm start family: (9,127,46) 12.08 -> (10,108,42) 16.29 [earlier teammate run] ->
  (18,63,34) 22.31 -> (18,63,26) 25.97. Error grows steadily as groups shrink; C 26 -> 34 (+144 terms)
  buys only 3.7 mHa. Reaching 12.2 at 18 groups would need far more terms, which removes the cost advantage
  (each +2 C at R=18 costs ~+1.2%).

GATE 1: FAIL (measured). Best parent 22.31 mHa, flat, vs gate <= ~14 with a downward trend (7-bit needs <= ~12.2).
Decision: STOP. No Stage 2/3. No files staged in work/chem_shape/best/.

Conclusion for the KB: the official cost model strongly rewards many small groups (inner prep ~ R*C*ceil((B+1)/16);
B <= 63 also cuts Q 405 -> 387), up to -15..-20% chemistry at equal vectors/terms. But accuracy at fixed vectors
and terms degrades fast with smaller groups: within-group weight couplings carry the cross-orbital Coulomb terms
(|offdiag WW^T| = 20x diagonal), so groups need many vectors. From ThemBones' 12.08 parent, split / duplicate+prune
warm starts converge to 22-26 mHa at (18,63,26..34). Earlier: (10,108,42) 16.29. The (9,127,46) family is the only
feasible 7-bit shape we can reach.
