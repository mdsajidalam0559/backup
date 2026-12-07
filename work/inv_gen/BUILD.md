# inv_gen BUILD log (plan A: FC fork)
Python for FC: /home/sajid/Work/google_quantum_ai/.venv_fc/bin/python (3.13.18, numpy 2.5.4, scipy 1.18.1, numba 0.68.1;
kickmix via sys.path data/kickmix). Fork copy: work/inv_gen/fc/ (Apache-2.0, ThemBones + Syed NOTICE files copied).

NEXT STEP: Phase 1 - decide the F3 (k>=8) absorption mechanism (FC has no idle host wire; study rithvik's x<64 body path
  or design a sub-tolerance flag injection), then MAIN-peak wire labelling. Phase 0 DONE (byte-exact).

## Log
- 2026-11-23: copied external/thembones_milestone-generators/invsqrt -> fc/invsqrt (+LICENSE, NOTICE, README, Syed NOTICE).
- Sandbox home: fc/home (Quantum/tools, qcc/ws/invsqrt_fc/{s18/srcM,s18/cfg,best/r59b0,s19/q18}, qcc/data/kickmix ->
  data/kickmix, qcc/.venv/bin/python -> .venv_fc python, BASE b196lend = c639a045 from work/tb_invsqrt/base.kmb).
  <HOME> substituted per their README. Driver copy fc/fc_stack.sh (emit check vs fc18_M skipped: that file is not shipped).
  Run: cd fc/home && HOME=$PWD bash Quantum/tools/fc_stack.sh q18 dq18c <fc>/invsqrt/prog/dq18c.staged.json 3
- Run 1 (fc_stack.sh): emit FAILED - cfg key "_fc18m9" points to qcc/ws/invsqrt_fc/s18/cub/m9dev.json, NOT shipped in the
  dataset (FC18-M9 device: one CCZ under m9 + CZ/Z/sign terms Q for digit 23's erase in row 24's undo; producer
  tools/invsqrt_fc_s18m9q.py from a spec made by invsqrt_fc_s18m9frame.py, which needs absent r65_inv_chainall_carry).
- Probe emit WITHOUT _fc18m9 (fc/m9probe/, old 2-part fix-up): works, toffolis_exp 1402.38 (record 1401.88; device saves 0.5),
  40 wires as on record. m9 site: HMR q36 b294 at kmx line 16168; roles v0..v6=q15..q21, d=q37,
  t0..t7=q12,q13,q14,q26,q30,q34,q32,q28; top=q36. Forms (their docstring): L1=v4^d, L2=v4^v5^t7^d^1, L3=v3^v4.
- Plan: simulate probe kmx (zero HMR mode, as their frame tool) to that HMR, write spec {inputs (16 wires sorted by
  index), rows (unique pattern, top)}, run their m9q.py -> m9dev.json, rerun fc_stack.sh; byte-exact = success.
- m9dev.json rebuilt (m9spec.py + their m9q): 6 CZ, 2 Z, sign 1, forms as docstring. Run 2 started (phase0_run2.log).
- Run 2: emit sha 8358a08eecabd6ed3bc7, toffolis_exp 1401.88, 40 wires = IDENTICAL to their record log [M]. m9dev reconstruction correct.
- Run 2: width step 40->39 and all-input check PASS (1401.873/shot rand), P1 pass 1427->1408 CHECK PASS (as record).
  Post-chain (invsqrt_fc_s7pubchain.sh) running at 12:15Z.

## Phase 1 notes (started while Phase 0 post-chain runs)
- FC flags in c639a045 (kwires.py): q23=k0, q24=k1, q34=k2, q35=k3=[k>=8], plain wires through the whole body [M].
- F3 host scan (hostscan.py/hostint.py, all 39 wires, special lanes x<64, 3 modes): NO wire is unread for >=100 ops
  anywhere in ops 2,000-22,000 (only tail intervals after 21.7k). => an "XOR the flag into an idle wire" marker is
  impossible in FC's body; absorbing F3 needs a design change [M].
- How rithvik does it (kenc.py, kpair.py on ../inv36b/cur.kmx): the 3 k wires hold k mod 8 in a GF(2)-mixed code
  (k=8 has the same 3-wire pattern as k=0, 9 as 1, 10 as 2) and the BODY DATA itself differs between x=y (k=8) and
  x=y*2^16 (k=0) - same n - on many wires (q17 marks all 32 pairs at op 6000; arithmetic wires diverge afterwards).
  So rithvik computes a genuinely different (still correct) body for x<64; k3 reappears as a plain wire only around
  the phase (12.5k-13.5k) and at the end (45.5k-53k). Mechanism not yet decoded [M].
- **PHASE 0 DONE (2026-11-23 12:17Z): byte-exact rebuild.** fc_stack.sh run 2 final sha c639a045edc88aed... = the public
  ThemBones file (cmp identical with work/tb_invsqrt/base.kmb); their exact proof vs base PASS on all 3,133,452 x, outcomes
  zero/one/rand x2 (1327 / 1425 / 1379.377 Toffoli a shot), 39 wires; wall 600 s on 1 core. Copy: fc/best/fc39_rebuild.kmb.
  Only deviations from their pipeline: emit check vs fc18_M skipped (file not shipped); m9dev.json regenerated (fc/m9spec.py).

## Phase 1 (b): sub-tolerance k>=8 flag injection in FC - NO-GO (2026-11-23)
Tools: fc/src_inj (env-guarded hooks INJ_F3/INJ_POS/INJ_PRINT in invsqrt_fc_g8.py; inert without env: emit sha
8358a08e unchanged), fc/emit_inj.sh, injtest.py, injpair.py, injword.py (+injtest_lib.py). Raw emit inj0_ref (40 wires):
F = q22..q25 (F3 = q25), DIV1 Z alloc at op 1471 (Z0 = q33), MAIN start op 5247 (U LSB = q29), END start op 9320.
- Inject at DIV1's appended dividend LSB (CX q25->q33 @1471, weight 2^-5 of delta, ~2^-26 rel.): the flag's information
  IS carried (x=y vs x=4y pairs, same n, differ without flag wires at every checkpoint 1.5k-9.3k) and F3 is AFFINE in the
  other wires during DIV1/DIV2 (1.5k-5k) but NOT from MAIN on (6k-9.3k) [M]. The generator cannot emit it anyway:
  h1c's MAIN synthesis fails ("no schedule within 1 temporaries") because MAIN's synthesized logic sees new patterns [M].
- Inject at MAIN's dividend LSB (CX q25->q29 @5247): word changes by <=1 LSB on 31/63 special lanes (error OK),
  non-special lanes untouched, info carried to END (pairs distinguishable via q0,q1,q27,q29,q31,q35), but F3 at END is
  neither affine nor quadratic in the 37 live wires (703-column GF2 test, 30,063 lanes) [M]. So dropping q25 over MAIN
  needs a degree>=3 recompute of F3 at END and a nonlinear un-inject in the mirror; and FC still has 39-wide points with
  all 4 flags live in DIV1/DIV2 (~40 ops) and END (~90 extra ops on k>=1 lanes), which this would not fix.
- Verdict: no cheap F3 absorption in FC. Next: (a) decode rithvik's mechanism.

## Phase 1 (a): rithvik's k-flag absorption - first look (2026-11-23)
- kpair.py on ../inv36b/cur.kmx at 25-op steps: (k=8 vs k=0 same-n pairs) only the flag wire q25 (= [k>=4] in kwires)
  distinguishes them up to op 5625; at op 5647 "CX q25 q17" then q25/q17 enter an adder column (CX..., X q17, X q25,
  CCX q17 q25 q23, ...): the flag is ADDED as an input bit of a PRE-DIV sum (sub-tolerance position presumably), after
  which the distinction spreads into data (q17 on all pairs, other wires on some). Same idea as our DIV1 injection.
  The 3 k wires then hold a saturating code (k>=7 -> 111) during the divider and k mod 8 later; the flag reappears
  as a plain wire near the phase (12.5k-13.5k) and at the end (45.5k-53k) [M, inv36]. NOT yet costed: how rithvik
  re-extracts it (the step that is nonlinear in FC's MAIN).
NEXT STEP: cost rithvik's re-extraction (trace ops ~12k-13.5k where k3 reappears: which wires feed it, Toffolis);
  then decide whether an FC port (inject in DIV1, re-extract before MAIN while F3 is still affine = free, i.e. absorb
  only over DIV1/DIV2) or a MAIN-span absorption with a nonlinear recompute is worth building.

## Phase 1 (a) result + A2 measurements (2026-11-23) -> A1-in-FC NO-GO
rithvik's k>=8 handling (kscan.py / kat.py on ../inv36b/cur.kmx, zero mode, all x) [M]:
- k>=8 exists as a plain wire only at ops 153-867 (NORM), 6204-7013, 12354-14122 (phase) and 47956-57216 (end).
- Body code: the 3 k wires hold a SATURATING code (k>=7 -> 111 in the divider) so data only has to tell k=7 from k>=8
  (x in [16,256), 240 inputs), not k=0 from k>=8. Re-extraction at the phase is ONE Toffoli: op 12354 CCX q18 q20 q21,
  where q20 = 1 on all k>=8 lanes and on 37.5% of k=7 lanes, q18 = data bit = 1 on all k>=8 lanes (~50% elsewhere);
  then HMR q18. At the end it reappears via a CNOT/SWAP network (free). Total k>=8 overhead in rithvik ~2-3 Toffolis.
Transfer test on FC (injsep.py, injrank.py; MAIN-start injection CX q25->q29 @5247; lanes x=16..255, 3 modes) [M]:
- k>=8 vs k=7 separable by NO affine function and NO "affine + one wire-product" at ops 5250 and 6000-9319; separable
  only by a general quadratic: greedy solution 95 product terms, symplectic rank 16 at 5250 (8 ANDs) and 94 terms /
  rank 20 at 9319 (10 ANDs) (upper bounds). Without injection: not even quadratic (control).
- So an FC port costs ~10 Toffolis per extraction at END + ~8 for the mirror un-inject, x2 for forward/mirror
  passes, ~30-40 total, before the remaining 39-wide points in DIV1/DIV2 (~40 ops) and END (~90 ops) are touched, and the
  generator itself cannot emit injected MAIN logic yet (h1c synthesis is truth-table driven and fails on new patterns).
  Budget for BOTH levers at 37q was 31.9 Toff-eq. => A1 in FC: NO-GO.
A2 measurements [M, mainlab.py on raw emit inj0_ref, k=0 lanes, 3 modes]:
- FC MAIN (ops 5247-9320) width hist: 35 at 888 ops (5400-9313), 34 at 1094, 33 at 1224. At the peak: 20 dividend/
  quotient wires (U), 7 divisor wires v (q15-q21), and 8 extension wires (N positions 28-35, q28,30,32,33,34,36,37,38);
  flags are zero on k=0 lanes. So FC's MAIN = 28-position N register + 7-bit divisor.
- 26 vs 27 slots: moot. FC's word is already 26 data wires + 1 constant token (ep_const 26); MAIN end: word 26 + v 7 +
  rest 2 (q27, q29) = 35.
Updated odds: FC fork beating our file at 37q ~10% (was 40%), at 36q ~5% (was 15%).
NEXT STEP: await coordinator decision (stop FC route / pivot). Candidate pivot: rithvik-structure generator using its
  saturating k code + 1-AND extraction, with FC's arithmetic ideas (9-bit divisor rows, LEND, synthesized fix-ups).
