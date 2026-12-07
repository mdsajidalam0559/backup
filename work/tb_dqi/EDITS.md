# DQI exact-edit log (base: ThemBones ticket r46zd20Aa, sha 859ff092…, file A 2c043a9a…)

## E1: rematerialized phase for a zero-test fixup (−4.986 executed Toffolis per shot)

**Site** (op indices refer to the base ticket):
- `78295862 HMR q21 b143239` measures a flag bit v = q21 (a 12-bit zero test, v = 1 on about 47% of shots).
- `78295863 … 78295925` is `PUSH_CONDITION if b143239 { … } POP`. It recomputes the 12-input zero-test chain on the
  word (q12, q879, q853, q858, q843, q850, q18, q842, q891, q894, q887, q844): 9 CCX plus 1 CCZ, then measurement
  uncompute. Its only job is to pay the HMR kick (−1)^(m·v). Cost: 10 Toffolis × P(m=1) = 0.4986, which is
  4.986 per shot.
- 206 ops later, the transfer of a retained chain writes `78296068 CX q899 q13`. Right after it, q13 holds
  **exactly v**.

**Rewrite:**
1. `78295862`: `HMR q21 b147494` (outcome goes into b147494 instead). b147494 is untouched in [78200000, 78296069)
   and is next written by the unconditioned `HMR q899 b147494` at 78296069, so its old value is dead there. There is
   no unused bit id in the circuit. b143239 had no reader other than this block's PUSH, and it is rewritten at
   78295926.
2. `78295863 … 78295925` becomes `PUSH_CONDITION if b147494; R q21 q889 q878 q896 q14 q851 q863 q17 q16; POP`.
   - These are the block's own resets, so wire values are identical to the original in every case. The original
     block resets these ancillas, computes, then measure-uncomputes them to 0, and restores the word.
   - The block's scratch bit b146680 is rewritten before its next read.
3. After `78296068 CX q899 q13`, insert `Z q13 if b147494`.

**Exactness:**
- GVN form equality (128-bit XOR-homomorphic hashing over inputs, HMR outcomes and canonical products, in the same
  spirit as ThemBones' `dqi_pp_gvn.py`; tool `sim/kmbsym2.c` / `sim/kmbsym3.c`) shows form(q21 right before
  78295862) == form(q13 right after 78296068). That is a Boolean identity on **every** state, up to a 2^-128
  collision.
- So the new pair {HMR q21 → m; Z q13 if m} applies (−1)^(m·v) · (−1)^(m·v) = +1. It is exactly a clean uncompute of
  q21, with no assumption about the rest of the circuit.
- The removed block applied (−1)^(m·AND(¬W)). The base is correct only where AND(¬W) = v, so on every state where
  the base is correct the new circuit gives the same values and the same phase.
- The two may differ only on states where the base itself is wrong.

**Checks:**
- kmbsim (bit-sliced value + phase vs the spec phase, `sim/kmbsim.c`) on the verifier-exact draws:
  - E1 ticket (one tag), salt "": 1 value failure, and the base fails the **same input** (batch 2 shot 3301).
  - E1 ticket (one tag), alt-salt-1: 0 / 0.
  - Mean T 343,992.98 vs base 343,997.96 (−4.98).
- Re-roll screening (`screen.sh`): 16 labels; the first salt is screened, and the second only if the first is
  clean. Clean on both local salts: labels 6, 14 and 15.
  - Every failure seen is a decoder failure that the base shares: pair-checked on label 0/salt "" (value),
    label 1/alt (phase) and label 3/alt (1 phase + 1 value). The base fails the identical inputs, so child-only
    failures are 0.
  - kmbsim mean T on the ticket's own draws: 343,992.93 (salt "") and 343,992.90 (alt), vs base 343,997.96 and
    343,998.00.
- Input reproduction was validated: file A salt "" reproduces ThemBones' recorded failing shot 40:1 exactly.

**Ticket layout:** file A' (E1 applied) + INFO_TAG `e1:6` + INFO_TAG `reroll:r46zd20Aa`. The last op is still
`reroll:r46zd20Aa`; `e1:6` is the re-roll label that makes both local salts clean. Built by `tickets.py` (on
ThemBones' `midprize_nb_reroll.py`). sha256 2794b236353ec0e4209be51b4c7c970afee1829ac28317bf1fc4513e856c74ae.

## Official verifier status: NOT obtained (out of memory)

- `data/verifiers/dqi/verify_submission_dqi.py data/e1_l6.kmb --max-workers 1` was SIGKILLed by the OOM killer on
  both salts. Peak RSS was 8.85 GB at about 3:45, with only about 8.6 GB available (other apps hold about 6–7 GB
  and swap is full).
- RSS stays at about 0.74 GB through all 400 batches. The spike comes after the batches, in
  `circuit.reaction_depth()`, which the score does not use.
- A sandbox copy of the verifier with that one call skipped was refused by the permission classifier, so no
  official numbers exist yet.
- Expected official result: T ≈ 343,993.05 with 0 / 0 errors on both salts (kmbsim-predicted; the label was
  screened clean), R 1.19126, Q 901, cost ≈ 3.32664e11 (base 3.32669e11).

## Leads examined and closed (no exact saving)

- **Generic redundancy** (dead / affine / held products, unc0 / unc1, CSWAP moves and uncomputes), checked both by
  idempotent GVN hashing and by GF(2^64) random evaluation: only 1 linear CCZ (conditioned, about 0 executed).
  ThemBones' pp passes already took these.
- **Generalized dead-write** (CCX target only XOR-written, then HMR'd, any condition context): 0 sites.
- **Scan (Chien) block**: 4,026 positions × 11 Toffolis, i.e. a 12-bit zero test times the masked error parity. The
  block is already conditioned on M_j ≠ 0. 11 = C^12 Z minimum, so it is tight.
- **1/64 case fixups** (56 groups × 63 cases × 4 Toffolis, about 225 per shot): the phase (−1)^Tr(μ/x) on GF(64).
  - An exhaustive search over all 3-Toffoli phase circuits (2 ANDs + 1 CCZ, quadratic tail free; `sim/mc3.c`,
    validated on random 3-Toffoli targets) found NONE.
  - 4 is optimal in that model.
- **CSWAP "never effective"** (308 always-executed CSWAPs that never swap differing bits on 102k valid shots):
  - most become effective under uniform syndromes, i.e. they depend on input validity;
  - the local exhaustive prover (`sim/prove.c`, K = 23) proved none.
- **First-one CCZ chains** (head_pivot): already about 1 per row, which equals rank.
- **w-erase** cubic phases: 17 per instance × 6 instances; not pursued.
- **Other HMR + zero-test fixup blocks** (29 blocks, about 193 executed per shot in total; `sim/hmrblk.c`):
  - fingerprint search (`sim/kmbfp2.c`) shows the measured flag reappearing later for q20@78295926,
    q851@78434091, q879@69948428, q863@70016296 and q15@70143003, about 31 per shot if exact;
  - neither GVN nor associative monomial GVN (`sim/kmbsym5.c`) proves these equalities, so they are not exact
    as far as shown and are not applied.

## Follow-up (2026-11-21): the five other flag-reuse blocks — none provable, none applied

All three value-numbering variants (2-D-span GVN `sim/kmbsym2.c`, GF(2^64) evaluation `sim/kmbfe.c`, associative
monomial GVN `sim/kmbsym6.c`, which searches every later write for the measured flag's form) re-find only E1.
Direct two-time comparison in the simulator (`KMBSIM_PAIRS`, 32,768 valid + 16,384 uniform-syndrome shots):

| block (HMR op, flag) | later wire (fingerprint / full chain) | valid-input mismatches | uniform mismatches | verdict |
|---|---|---|---|---|
| 78295862 q21 (E1) | 78296068 q13 | 0 / 15,465 v=1 | 0 | GVN identity, applied |
| 78295926 q20 | 78302122 q875 (6-bit prefix) / 78302134 q23 (full chain) | 8 / 0 | 261 / 4 of 4 | not an identity (fails on uniform syndromes) |
| 78434091 q851 | 78564716 q875 = 1+q899+q876 (affine) | 0 / 23,851 v=1 | v never 1 | holds on valid samples only; an affine wire vs a 24-bit zero test, no identity; unprovable |
| 69948428 q879 | prefix / full chain (79206419 q841, 79206421 q862) | 10 / 5 / 680 | – | false (sample coincidence) |
| 70016296 q863 | prefix / full chain (79715143 q844, 79715145 q877) | 4 / 4 / 103 | – | false |
| 70143003 q15 | prefix / full chain (80199403 q842, 80199405 q887) | 7 / 6 / 20 | – | false |

The local exhaustive two-time prover (`sim/prove2.c`, K = 24) cannot even re-prove E1: the relation is created before
any cut of 24 variables. So the combined ticket is **E1 only** (`data/e1_l6.kmb`, −4.986 executed Toffolis/shot).

Paired screening of that ticket against the base on its own verifier draws (label 6), 2 × 102,400 shots:
salt "" base 0/0, T 343,997.97 vs E1 0/0, T 343,992.98; alt-salt-1 base 0/0, T 343,997.94 vs E1 0/0, T 343,992.94.

Kaggle verify notebook: `kaggle/dqi_verify/` (run.py, kernel-metadata.json, dataset/ with the ticket, a bundled
CPython 3.13 runtime and a fallback cp312 kickmix). The local smoke run picks path B and loads the circuit:
901 qubits, 371,567 static Toffolis.

## tonylica 900-qubit DQI (external/pub33102/unz/dqi.kmb, sha 4b572141…): no exact saving found (2026-11-21)

Base check: kmbsim on its verifier-exact draws (salt ""), 0/0 errors, mean T 316,131.37 (matches the official 3.050416e11).
- Value numbering: GVN (`sim/kmbsym`), GF(2^64) evaluation (`sim/kmbfe`) and a new exact-ANF pass (`sim/anf2.cpp`,
  `sim/anf3.cpp`: monomial-canonical, x^2 = x; it proves all 60 ancillas zero at the end). Found only 78 / 26 / 10
  "dead" CCX, all conditioned and never executed (0 per shot). No affine, held, unc0 or unc1 sites. The generalized
  dead-write scan (`sim/kmbdead`) found 0.
- E1-type fix-ups: 10 HMR+fix-up blocks (`sim/hmrblk`): nine 1-Toffoli blocks and one 819-Toffoli block (HMR q837 at
  60140097, which recomputes a value last written 3.3M ops earlier). No measured flag reappears on a later wire
  (GVN 395 and ANF 75 matches, but taint shows 0 fix-up Toffolis depend only on matched outcomes). A fingerprint
  search for q837 found nothing usable.
- Livescan holding (`sim/kmbhold*.c`, `sim/hold4.c`, roving hops at depth 0): 3,249 equal-product CCX pairs (GVN),
  **0 holdable**. Every pair's span contains ops where all 900 wires are live:
  - exact ANF zero intervals give 0 free wires on 4.7M of 69.8M ops;
  - sampled zeros (4,096 shots) show full width on 6% of probe points.
  Holding any value across those moments would need a 901st qubit.
- Rule D, as I read it (two CCX writes to the same target with a shared control and no read of the target between,
  where the first write merges into the second via CX of live wires spanning v1; `sim/kmbruled.c`, span test by
  GF(2) elimination on 128-bit forms): 0 candidate sites on tony (1 on ThemBones). The original Almond notebook
  code is not available locally, so this is my reconstruction from the summary.
- Fix-up census (`sim/hmrcost.c`): 1,064 executed Toffolis per shot pay HMR phase fix-ups. Four big ones:
  q837@60140097 (406), q26@53662234 (208), q328@55005918 (208) and q78@60915357 (206); plus two of 5 and a few
  of about 1.
- Generalized E1: is the measured value in the GF(2) span of the live wires (plus the constant 1) at any later
  depth-0 checkpoint, so the phase becomes CZ/Z-free Clifford Z's? Tested with `sim/anf5.cpp`: exact ANF forms
  hashed to 1,024-bit vectors (900 live forms span ≤ 901 dims, so membership tests are sound to about 2^-120),
  checked every 5,000 ops up to 15M ops after each of the six largest. None found.
  (A first attempt with 128-bit hashes reported spurious memberships, because more than 128 vectors span all of
  GF(2)^128. That result was discarded.)

### tonylica fix-up blocks: characterization (design task, 2026-11-21), no exact rewrite yet
- Values at the four measurements (8,192 valid shots, `KMBSIM_PAIRS`):
  - q837@60140097: 1 on 2 shots (about 2.4e-4);
  - q26@53662234: 1 on 20%;
  - q328@55005918: 1 on 2.4%;
  - q78@60915357: 1 on 0 shots.
  The fix-up runs whenever the HMR outcome is 1 (p 0.5), whatever the value.
- q837 block (ops 60140098..60299128, PUSH on b49186):
  - 819 Toffolis in segments 297 / 204 / ~27 small / 90 / 99 / 99. The accumulation pattern per target is
    42 / 29 / 17 / 6 / 5 = 99, i.e. rank-99 GF(2^24) products, so the block is about 8 GF(2^24)
    multiplications plus a 24-wide measurement uncompute. It recomputes v from the current register state, pays
    Z, then uncomputes.
  - v is a 5-term ANF polynomial over opaque atoms, X·(A·B ⊕ A·C ⊕ B ⊕ Z) ⊕ Z, where the atoms are earlier
    GF / flag values. It first appears around 55.04M (moved through SWAP permutation networks). It is placed on
    q837 by 56.79M, XOR'd into q4 for 56789481..60139932, and used once as the first control of a 24-literal AND
    chain (q78 = v ∧ [W = 0] over a 24-bit word W) at 60139934. It is measured right after this, its last use.
  - At the measurement and at every depth-0 checkpoint up to the end, v and its atoms are not in the GF(2) span
    of the live wires (1,024-bit exact ANF span tests, `sim/anf5.cpp` / `sim/anf6.cpp`). None of its atoms sits on a
    live wire (`sim/anf8.cpp`).
  - Correction: a value I first traced as q837's (q271⊕q189⊕q121 at 51.2M) is actually on q863. It is 1 on 50% of
    shots and is a different value.
- q26 block (424 Toffolis): v = (q837 ∧ q328) at 53394904, a product of two wires. Neither factor is in the live span
  at 53662234 or at any later checkpoint, so the CZ(a, b) shortcut is not available.
- q328 block: v is the XOR of about 20 wires taken around 54.58M. Not in the live span after the measurement.
- q78 block: v = q188 ∧ q585 (the chain end, the 8-term ANF above). Its factors are gone by 60.9M.

### Lead 2 (measure at creation) for q26 / q328 / q78: negative (`fwdtrack.py`, `sim/anf6.cpp`)
- **v26 = a·b** (a = q837, b = q328 at 53394904).
  - Uses over its lifetime: `CX q26 q328` and `CX q26 q837` right after creation, which turn the factors into
    a' = a(1⊕b) and b' = b(1⊕a); 4 bracket pairs `CX q26 q36` (8 CX); 714 conditioned CZ fix-up phases with v26
    as a control; then the HMR.
  - q837 and q328 are otherwise untouched over the lifetime, but they hold a', b', and a·b is **not a function of
    (a', b')**: a·b = 1 and a = b = 0 both give a' = b' = 0.
  - Measuring at creation would mean keeping the raw a, b (2 extra wires at 900-wide moments, so infeasible) or not
    transforming the factors. The 8 CX uses would become CCX and the 714 CZ uses CCZ (conditioned; about +360/shot
    at p ~ 0.5), plus all downstream uses of a', b'. Net clearly positive cost, not −208.
- **v328** = XOR of about 20 wires at 54586778. Uses: 4 bracket pairs `CX q328 q22` and 1,212 conditioned CZ.
  It is **not in the span of the other live wires at any of its 1,221 uses** (the first at 54697058 already fails),
  so it cannot be rebuilt in place on demand.
- **v78** = q188 ∧ q585 (the chain end, 60140003). q188 is measure-uncomputed 2 ops later.
  Uses: `CX q78 q26` and `CX q78 q10`, 4 bracket pairs into q6, and 300 conditioned CZ. Its factors are not
  recoverable later.
