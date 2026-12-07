# word_descent: live-word descent on other batches (goodpjw v30 idea) -- started 2026-11-27/28

Base: v24 chemistry work/v24/stage/dfthcsos (lambda_eff 46.912986722, official 249,048,849.133 both salts, T 13,108).
Rules: heavy compute -> private Kaggle (sajid0559); local light/nice'd/<=3 workers; nothing public; no submissions.

## Files
- nb30/cellNN.*: goodpjw v30 notebook cells (Apache-2.0), extracted.
- wlib.py (live mask), score.py (closed-form scorer: L = leff + y1 e1sq/T^2 + y2 e2sq/T^2 - y3 gap at fixed weights,
  y = KKT multipliers; exact single-move dL, verified vs full recompute to 1e-12), descent.py (greedy coordinate descent).

## Findings (Gate 0)
- goodpjw v30 vs v29 words: 257 LIVE words changed (slots 45-54 = batches 9,10; all 16 low columns, all banks) + 379 dead words
  of batches 9/10 re-chosen. All live moves EVEN (bit 0 kept), bit5^bit6 kept (wrap mod 128), no word to/from 0 mod 32.
- Why even: D_k bit 0 (every slot) is LINEAR in the loader features (verified k2, k9): bit 0 is handled by the linear rest,
  bits 1..5 by products (OUT25), bit 6 = bit 5 xor low product (5 free quad features). So even moves change D in product bits
  -> full loader re-solve of k and k+1 (goodpjw: 9, 10, window 11).
- Bit 0 of D_k is LINEAR (separable f(bank) xor g(low)) for non-window loaders 2,3,4,6,8,9,10,12,13,14; windows 1,5,7,11
  load bit 0 via products, but their RELEASE masks + final section can XOR any function in their span.
- NEW LEVER (ours, not in goodpjw): FREE BIT-0 MOVES. Flip bit 0 of slot s of batch k (k=1..14) at addresses with
  f(bank) xor g(low) = 1, with (f,g) in the free linear span of loaders k and k+1 (checks.npz: non-window loaders 1 parity
  check on f; windows 6 checks incl. 5 on g). Zero Toffoli change: only the linear rest (R rows / release masks) changes.
  Each flip is a forced-sign +-1 word step (pi/64).
- Emitter: emit30.py (goodpjw cell-5 code) reproduces ALL 14 v24 loaders byte-exactly (t_emit.py). lin0.py (R edits),
  win0.py (window release-mask edits), build_set.py (new bit-0 words -> loaders, simulated on all 1,219 addresses forward
  and back, same Toffoli counts) TESTED on a synthetic change of batches 2,4,11,14 (tmp/testset): OK, 3,304/pass.
- Even-step (goodpjw-type) moves need full re-solves of loaders k, k+1 (all low columns, all banks): NOT feasible for us
  (no planted block-1 solver, no window builder, 2-corr columns out of reach; see loader_attack Session 8).
- Calibration (r29 point, batches 9-10, steps +-2/4/8, K=12/round): closed form -7.6e-4, -1.39e-3, -1.80e-3 after 12/20/32
  changed words (goodpjw: closed form -2.28e-3 with 257 words, realised -1.28e-3 after refit). Stopped after 3 rounds.
- RESULT free bit-0 moves (bit0.py, v24, batches 1-14, 1 round, 105 s): ZERO accepted. Single +-1 flips: median cost
  +1.5e-4..+1e-2 per flip, only ~5-8% negative per slot; a bank row = 16 forced-sign flips is always net positive, so no
  separable pattern f(bank)^g(low) has negative cost. (Individually chosen +-1 moves would be worth ~-4e-4..-7e-4 per
  slot closed form, but that breaks bit-0 linearity -> extra Toffolis.)  Same argument for product-span moves in loader 14
  (codewords of a ~229-dim code inside ~85 negative cells: expected count << 1).
- Special-column-only routes (the only normal-free re-solves; pairs sharing a special column): batch 3 col 7 (k3 3-corr,
  k4 col 7) closed form -7.1e-5 (10 words); see runs/sc_*.out for batch 9 col 7 and batch 3 col 3 (k4 col 3 = 2-corr hard).
- Free bit-1 moves (bit0.py BIT=1, forced +-2 steps): also ZERO accepted (runs/b1_v24.out).
- Special-column-only routes, closed form at v24: batch 3 col 7 -7.1e-5 (10 words), batch 9 col 7 -9.2e-5 (16 words),
  batch 3 col 3 -3.2e-5 (needs k4 col 3 = 2-corr hard). Feasible-in-principle set {b3c7, b9c7} = -1.6e-4 closed form
  = 3.4e-6 relative even if fully realised; also needs 3-corr column re-solves in k3, k4 (col 7), k9, k10 never done end to end.
- Per-batch even-step lever at v24 (est_batches.py, runs/est_batches.out; closed form, fixed weights): independent sum of
  best negative move per word / exact top-12 gain:
  b0 -6.5e-6/-5.3e-6, b1 -3.0e-4/-2.4e-4, b2 -2.6e-4/-1.9e-4, b3 -1.28e-3/-4.1e-4, b4 -8.1e-4/-2.5e-4, b5 -1.8e-4/-0.9e-4,
  b6 -8.2e-4/-2.5e-4, b7 -1.04e-3/-5.6e-4, b8 -1.83e-3/-4.3e-4, b9 -1.08e-3/-3.8e-4, b10 -7.2e-4/-3.2e-4,
  b11 -7.6e-4/-2.5e-4, b12 -9.1e-4/+0.8e-5, b13 -1.23e-3/-3.0e-4, b14 -1.37e-3/-3.2e-4.
  i.e. the lever is real everywhere (incl. batch 9 again after the refit moved the multipliers) but every batch needs
  full re-solves of loaders k and k+1 at the same count.

## GATE 0 DECISION (2026-11-27 ~22:45 IST): STOP.
No batch set that our tools can re-solve reaches 1e-5 relative (4.7e-4 abs): best feasible = special columns only,
-1.6e-4 closed form (~3.4e-6 rel at 100% realisation; goodpjw realised ~56% of closed form). Zero-Toffoli linear-rest
moves (bits 0/1, all batches 1-14) give nothing. Nothing pushed to Kaggle, nothing staged in best/.

## CHECKPOINT (Kaggle kernels)
| kernel | job | pushed | status |
|---|---|---|---|
| (none) | all Gate-0 work was local, nice'd, 3 threads | - | - |

## NEXT STEP
- Only if a full loader re-solver exists (planted block 1 + zero-column dead-word design + blocks 2/3 (zsa) + 3-corr
  columns, and a window builder for batches next to 1/5/7/11): run descent.py on batch k, re-solve k and k+1, refit
  (refit/: REFIT_SRC=<npz from refit/mk_src.py>), emit with emit30.py, verify both salts. Best targets by closed form:
  batch 8 (loaders 8 (2+2 hard cols), 9), 3 (3, 4 (col 3 hard)), 14 (14, hard cols), 13 (13, 14), 7 (window 7, 8).
- Emission tooling is ready and verified (emit30.py byte-exact on all 14 loaders; build_set.py for linear-rest edits).
