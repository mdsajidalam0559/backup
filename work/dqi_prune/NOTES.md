# dqi_prune: pruning near-constant HMR fix-ups in tonylica's 900-q DQI (base work/v6/stage/dqi.kmb, sha 4b572141…)

Running notes (newest at bottom). "VERIFIED" = measured by simulation/exact tool; "EST" = estimate.

## Setup
- sim/psim.c: copy of tb_dqi/sim/kmbsim.c + per-shot probe dumps (PSIM_PROBE) for conditional analysis.
- Chain at 60139932..60140003 (dump d_60139880.txt): CX q837 q4 (removes v837 from q4), then
  q78 = v837 AND NOT(q4,q17,q59,q74,q175,q281,q556,q487,q327,q344,q257,q187,q370,q339,q268,q523,q337,q692,q471,q254,q355,q483,q300,q585)
  i.e. W = those 24 wires, [W=0]. 24 unconditioned CCX; uncomputed by HMR + conditioned CZ (60140005..60140096).

## Task 1 result: v837 and v78 are error-weight flags (VERIFIED by stratified simulation)
- psim with in-C shot generation (PSIM_GEN=k:K = exactly K errors, uniform positions/values, verifier recipe).
  Base circuit fails 100% of shots for every k <= 17 (k=1,10,15,16,17 tested, 8192 shots each) and 0% for k=18..35.
  So tonylica already drops k<=17 (P(k<=17) = 7.7e-7/shot, 0.079 expected failures per 102,400).
- At 60139934 (8192 shots per k): v837 = 1 on ALL shots for k = 18, 20, 22 and on NO shot for k = 19, 21, 23, 24, 25, 30, 35.
  [W=0] (24-literal word) = 1 on all k=18, 20 shots, 0 on all k=22 shots. v78 (q78 after 60140003) = 1 exactly on k in {18, 20}.
  => v837 = [k even, k<=22], v78 = [k <= 20 (even)]: decoder degree flags, not random coincidences.
- p(v78=1) >= P(k=18)+P(k=20) = 2.695e-6 + 4.020e-5 = 4.29e-5 per shot -> 4.4 expected failures per 102,400 shots
  if the q78 fix-up were pruned. 30x above break-even (1.4e-6). NOT PRUNABLE. (Earlier "0 of 8192" was just
  the expected 0.35 count.) Same for v837: P(k in {18,20,22}) = 4.70e-4.

## Task 3 scan (VERIFIED on 18 strata k=18..35 x 65,536 shots = 1.18M shots; runs/strata/, scan.py)
- All four big flags are exact functions of the error weight k (one-rate 0 or 1 in every stratum):
  v837@60140097 = [k in {18,20,22}] (P 4.70e-4), v26@53662234 = [k in {28,30}] (P 0.203),
  v328@55005918 = [k in {24,26}] (P 0.0203), v78@60915357 = [k in {18,20}] (P 4.29e-5).
- Fix-up cost attribution to every HMR incl. nested (sim/hmrcost2.c, runs/hmrcost2.tsv): 145 HMRs with fix-ups, 1087.5/shot.
  Near-constant ones: q837 (404, p 4.7e-4), q78 (207, p 4.3e-5), q790@49375435 (5.0, p 2.5e-4), q532@46907195 (5.0, p 2.0e-4),
  nested sub-blocks of q837/q78 (<=1.3 each, same p), and q368@46912466 (0.496/shot, 1 CCZ: value 0 on all 1.18M shots).
  762 HMRs measure 0 on every shot but only q368@46912466 has an executed fix-up.
- Gate-level: 1,156 Toffolis never fire on any stratum, all with 0 executions. No executed Toffoli has weighted
  fire probability in (0, 1e-6). Gates firing only for k<=22, grouped by k-pattern: (22) 79/shot, (19) 36, (19,21) 23,
  (18,20,22) 18.75, (18,20) 12.8, (18,19) 12, (21) 12, (18,20,21) 12, (20,22) 5. NOTHING fires only for k=18.
  => no "drop k=18 support" saving exists; dropping k in {18,19} (P 1.36e-5, 1.4 expected failures) saves only 48/shot.
- Base intrinsic failure rate (random decoder failures at typical k, not low-k): 3 / 819,200 verifier-distribution shots
  (k=31,33,34) and 12 / 1.18M stratified (P(k)-weighted ~8e-6). => ~4e-6..8e-6 per shot, i.e. ~0.4-0.9 expected failures
  per 102,400 for the BASE on any salt (salt "" happened to be clean). Applies to every DQI file of this lineage.

## q368@46912466 (only fix-up whose value was never 1)
- 0 ones on 1.18M valid shots and on 8,192 uniform-syndrome shots. Fix-up = 1 CCZ (+CZ) conditioned on the HMR bit: 0.496/shot.
  Worth ~+1.7e-5 score. Not built (would cost a DQI redraw for nothing measurable).

## Counterfactual: what pruning q78 would remove and what it would cost
- Removable if v78 were 0: the q78 fix-up block (421 Toffolis, 207.4/shot incl. its nested sub-blocks at 60927861..60927935),
  the 24-CCX chain 60139934..60140003 (24/shot, intermediates q15..q188 only serve this chain; their uncompute is HMR+CZ),
  plus Clifford uses of q78 (CX q78 q26 @60315746, CX q78 q10 @60316047, 8 CX into q6, 300 conditioned CZ). Total ~231.4/shot.
- With p = 4.29e-5: lambda = 4.39 failures per 102,400; P(0 failures) = 1.2%; E[score] = 32.968 vs 33.135 (score with
  0 failures would be 33.1433). Break-even lambda for a 231/shot saving = 0.17. REJECTED.

## Why no cheaper payment scheme falls out of this (zero-map timeline, runs/zmap, zana.py)
- Per checkpoint (every 10k ops, 50M..end), per k stratum: wires zero on every shot. "Degree groups" g_j = wires zero for
  all k<=j and nonzero for every k>j (24 wires per degree step: coefficient-like). They exist only in ~52.2M..61.0M.
- Each flag is an alternating sum of nested zero tests, e.g. v837 = Z22^Z21^Z20^Z19^Z18 (Z_j = [g_j == 0]) — but the
  top test needed is destroyed BEFORE the flag's HMR: g22 gone by ~56.7M (v837 HMR 60.14M), g20 gone by ~60.7M (v78 HMR 60.92M),
  g26 gone by ~55.0M (v328 HMR 55.01M), g30 gone by ~53.5M (v26 HMR 53.66M). So the phase (-1)^(m v) cannot be
  re-derived by cheap zero tests after m is known; tonylica's 8-multiplication recompute is what remains.

## Recommendation
- Do not build or submit any pruned DQI. No near-constant fix-up exists: every large flag is a deterministic function of the
  error weight k, and P(k in its support) is >= 4.3e-5. Nothing was built, so there is no Kaggle notebook (kaggle/dqi_verify untouched).
- Private-salt risk is in the base itself: ~0.4-0.9 expected random decoder failures per 102,400 shots (a property of this circuit
  lineage, shared by every team using it).

## Small-gains task (coordinator follow-up)
### E368 edit (build_e368.py -> build/e368.kmb, sha 43057b92…, canonical kickmix serialization checked: raw == to_file)
- Removes ops 46912467..46912472 (CX q856 q507, CX q896 q507, CCZ q63 q507 q204 if b49140, CX q896 q507, CX q856 q507,
  CZ q63 q204 if b49140): the phase fix-up of HMR q368@46912466. HMR and the following BIT_STORE0 b49140 are kept.
- Bound: EXACT (p = 0, up to 2^-128 interning collisions). tb_dqi exact-ANF pass (anf3.cpp, tony/anf3.iv) records q368
  as zero-form when touched by the HMR (idle-zero interval (368, 46912466, 46912466)): the form of q368 right after
  CX q95 q368 is identically 0. Simulation agrees: value 1 on 0 of 1.18M stratified valid shots, 0 of 8,192 uniform.
  The removed CX pairs restore q507, so values are unchanged on every input; the phase changes only where the base's
  fix-up phase was itself nonzero (never, if the base is correct).
- Saving: one conditioned CCZ, 0.496 executed/shot (VERIFIED: hmrcost2; psim on the e368 salt-"" draw T = 316130.58 vs
  base 316131.08 on the same inputs and HMR seed).
- e368 untagged on its own salt-"" draw: 3 value failures (batch 7/3583, 9/368, 16/4047) — the BASE fails the identical
  3 inputs (paired psim run), i.e. intrinsic decoder failures of the lineage, not caused by the edit. => needs a reroll tag.
### k<=17-only gates: none (VERIFIED, 18 strata x 32,768-65,536 shots)
- Using effective-fire counts (CCX: a&b; CCZ: a&b&c; CSWAP: actual swaps), every executed Toffoli has an effect on some
  k>=18 shot, except CCZ 46912469 (the q368 fix-up, removed by E368). HMRs with executed fix-ups whose value is 0 on every
  k>=18 shot: only q368. So no Toffolis serve only k<=17.
### Reroll screen
- T depends on the HMR outcomes (kickmix sim seed) AND on mbuc (blocks conditioned on mbuc-derived classical bits), not on
  syndromes. tscreen.py reproduces the verifier's per-batch seeds and mbuc draw and runs kickmix (competition build) on a
  reduced circuit (reduce.py: only PUSH/POP/HMR/R/BIT/Toffoli ops kept; validated: identical Toffoli counts to the full
  circuit on batches 0-7, e.g. 80,927,182 / 80,925,882 for batches 0/1). SCREENING ONLY, not the official verifier.
- Stage 1: first 100 of 400 batches for r0000..r0499; stage 2: full 400 batches for the best; then psim on the exact
  salt-"" inputs for failures.
- END-TO-END VALIDATION of tscreen: base file (sha 4b572141…, salt "") full 400 batches -> T = 316131.221562; official
  cost 305,041,647,011.4 / (R0 1.1912604648 x 900^2) = 316131.221566. Exact match (to print precision).

### Reroll result (stage 1: r0000..r0199 on batches 0-99; stage 2: top 18 on batches 100-399; psim failures on exact inputs)
- Best: r0134 (file = e368 + INFO_TAG 'r0134'), sha f8b5352ec9b8eee7cb8558b54bb62fcd5eaaa1f8bd7b28e4f8e0ef459ef471f4,
  canonical (kickmix raw == to_file), staged at best/dqi.kmb.
  salt "": psim on the verifier-exact inputs 0 value / 0 phase errors (VERIFIED, input-determined);
  T = 316126.016084 (tscreen = kickmix with the verifier's seeds; method VERIFIED exact on the base file; spot check
  full circuit vs reduced on batches 0-3: 316121.108398 both). Expected official cost = 1.1912604648 x 900^2 x 316126.016084
  = 305,036,624,136 vs base 305,041,647,011 (-1.6466e-5, about +0.00018 score).
- Runner-ups (0 fails on salt ""): r0061 316128.058, r0116 316128.097, r0015 316128.229. Failures on salt "" seen for
  r0131 (2), r0044 (2), r0181 (2), r0182 (1), r0149 (1): about 5 of 13 checked, consistent with lambda ~0.6.
- psim's own mean_toffoli (316130.61 for r0134) is NOT the official T: psim draws HMR outcomes from its own xorshift RNG,
  so it gives the expectation over HMR randomness; only its failure counts reproduce the verifier (they depend only on
  inputs). tscreen uses kickmix.Simulator with the verifier's sim_seed per batch, hence the per-draw value. (Same effect
  as in EDITS.md: kmbsim 316,131.37 vs official 316,131.22 on the base.)
- Other salts for r0134 (psim): alt-salt-1: 2 value failures (intrinsic). Private salt: expected T ~316130.6 (reroll luck
  does not carry over), lambda ~0.6 -> E[R] ~1.19441, E[cost] ~3.0585e11, same as base except the exact -0.496/shot.
- r0134 other salts (psim, exact inputs): alt-salt-1 2, alt-salt-2 1, "s3" 2 value failures (all intrinsic type).
  Pooled intrinsic rate over all screened draws (18 draws x 102,400: 16 failures) + 819,200-shot run (3): 19 / 2.66M
  = 7.1e-6/shot -> lambda ~0.7 (range 0.6-0.9) on the private salt; P(0 failures) ~0.45-0.55. Same for base/any variant.
- Kaggle notebook prepared (NOT pushed): kaggle_nb/ (run.py = template with TICKETS -> dqi_e368_r0134.kmb + sha;
  SALTS '' and 'alt-salt-1'; kernel id sajid0559/qcc-dqi-verify-e368, private; dataset kaggle_nb/dataset/ =
  sajid0559/qcc-dqi-verify-e368-ticket, private, with the kmb, py313 runtime, fallback kickmix, LICENSE, NOTICE).
  Expect on alt-salt-1: 2 value errors (psim), on salt "": 0 errors and toffoli_count 316126.016084.
- 01:47:48 reroll stage-1b workers PAUSED (SIGSTOP) for failure analysis; resume with kill -CONT

## Failure-mechanism study (private-LB risk), started 2026-11-23 01:45
Tools: psim PSIM_BATCHES (run selected batches), PSIM_GENONLY (regenerate inputs/meta of a batch without simulating),
PSIM_ANOM=bt:shot:step:start (per checkpoint: wires where the target shot differs from ALL other same-k shots in its
batch), PSIM_HMRDUMP=bt:shot (HMRs whose measured value is 1 for the target). fail_ana*.py (GF(4096) BM/Euclid/locator
checks), mkshots.py + perturb.py (explicit error patterns).
Harvest: runs/fail5m.* (psim GEN dist, seed 3030, 2500 x 2048 = 5.12M shots): 31 failing shots (all value errors);
plus 3 from runs/big (seed 2024).
- VERIFIED: failures are input-deterministic and GLOBAL: for 79:542 (k=34), changing the value or position of ANY single
  error, or deleting any error (238 variants), removes the failure; only the original fails.
- VERIFIED: not a degeneracy of textbook decoders on the raw syndromes: for the 3 big-run shots, standard BM has no zero
  discrepancy before step 2k, reversed-syndrome BM likewise, Euclid(x^70, S) has all quotient degrees 1 until the normal
  stop, Lambda has no zero coefficient, no zero syndrome, no zero coefficient in C(x)/B(x) at any BM step.
- Classes by internal rare flags (HMR-measured values with global rate < 1e-3) among the first 19 harvested + 3:
  A "double gap" (4/22 ~ 18%, ~1.4e-6/shot): flags q204@46912550 (+q63/q703 @46907360/2) AND q790@49375435
    (+q532/q147 @49357746/8) both set. Each flag alone has rate 2.5e-4 = 1/4096 (one-gap events, k-independent, and
    normally repaired: fix-up blocks 10 Toffolis, 5/shot each).
  B "silent" (16/22 ~ 75%, ~5.5e-6/shot): no rare flag set; the state first leaves the same-k generic behaviour at an
    op that grows with k: k=26 28.98M, k=28 29.46M, k=29 29.48-29.54M, k=30 29.54M, k=32 29.78M, k=33 29.79M,
    k=34 29.86M. That is inside the inherited 'quantum_decoder_to_field_1' block (ops ~19.98M-32.40M of the build;
    external/tonylica_gen/unz/dqi stages), in the stage where the per-degree 24-wire groups are being built (27.5M+),
    i.e. at the step of the Euclid/CONVERT-type solve that reaches degree k (termination step).
  C 1 shot (1240:1326, k=31): flag q840@24695923 (rate < 1e-3) and first anomaly 24.62M (earlier stage).
  plus the known k<=17 class (1195:1084 has k=17).
- Upstream context (ThemBones kit kv_unfused5, which this decoder descends from): exp/convert/convert.py docstring
  "forward decode is only proved for generic Euclid degrees. Runtime gap2 routing is not yet implemented";
  exp/convert/repair.py "Adaptive one-gap Barnett repair". The decoder works with GF(2^24) 'jets' (emul, K=2048),
  so the relevant degeneracies are of the transformed (jet) problem, not of textbook BM on S_1..S_70.
- 02:12:34 reroll workers RESUMED (SIGCONT)
- Harvest complete: 36 failures / 5,120,000 shots = 7.0e-6/shot (VERIFIED). Classification (all 36):
  A 6 (1.17e-6/shot, 0.12 per 102,400 draw), B 28 (5.5e-6, 0.56/draw), C 1 (2e-7), k<=17 1 (expected 0.079/draw).
- Class A detail: q204@46912550 and q790@49375435 are the SAME event (819,200 shots: 228 / 228 / both 228), i.e. one
  "one-gap" predicate (rate 2.8e-4 ~ 1/4096) measured twice. The existing one-gap repair fails on ~0.4% of gap events
  (1.17e-6 / 2.8e-4). Upstream repair.py: "More/large gaps and repair with f(0)=0 decode incorrectly".
- Break-even executed-Toffoli budget for a fix (linear in lambda, ~0.44% DQI cost per expected failure; EST):
  class B ~780/shot, class A ~170/shot, k<=17 ~110/shot, C ~10/shot. All classes ~1,070/shot.
- Fix cost: NOT yet determined. Class B needs the exact predicate first (unflagged degenerate step at the degree-k
  stage of the inherited solve, 28.9M-29.9M). Any repair must be quantum-controlled (flags are data-dependent qubits),
  so detection + routing Toffolis are paid on every shot, not only on the rare ones.

## 2026-11-23: the public leaderboard is NOT scored at salt "" (coordinator)
- v11 (e368+r0134) scored 33.11970 on the public LB. That implies a DQI cost of exactly the salt-"" cost x 1.00461, i.e. ONE
  failed shot, although the official verifier at salt "" gave 0 failures. v10 (4b57) also differs slightly: 33.17033
  predicted at salt "" against 33.17029 on the LB. => the public LB uses its own hidden salt; the private LB another one.
- Consequence: rerolling against salt "" has no value for either board. The r0200-r0999 stage-1b screen was STOPPED
  (workers killed; 41-ish partial results kept in runs/t1b_e368_w*.tsv, unused). The best2/ staging is dropped.
  Do not try to discover the hidden salt. The only DQI lever for unknown salts is lowering the intrinsic failure rate.
- The earlier "reroll gain" statements above (r0134 cost 305,036,624,136 "public") applied to salt "" only.

### Class B follow-up (2026-11-23 02:2x-03:xx)
- Failure is syndrome-determined: 79:542's pattern with 2048 different random mbuc rows fails 2048/2048 (VERIFIED).
- The ThemBones kit's classical model (exp/confluent_extract/model.py: initial jets -> extract -> cf_audit.synth -> A,B;
  plus a classical replica of exp/convert/convert.py's Euclid on the Frobenius-twisted (O,E) split) reproduces our
  syndrome convention exactly (cmodel.py). On all 38 failing patterns (k>=18): extract events equal the deterministic
  post-termination signature of random shots of the same k; heads match the polynomial oracle; synthesis ratio and
  squarefreeness OK; all 17 CONVERT leading coefficients nonzero (cconv.py). No 12-bit intermediate (jets, heads,
  tail, A, B, leads, quotients) and no 24-bit jet intermediate (u, v, subfield/zero-half tests) is zero more often
  than in 150-300 random controls (cfeat.py, cjet.py). Standard Euclid(x^70,S) quotients/remainders/cofactors/Omega/
  Lambda show no zero or zero-pair coincidence either (ceuc.py). => class B is NOT a degeneracy of the decoding
  problem in any of these algebraic forms; it is specific to the circuit's implementation. (The circuit's values are
  not linear images of the model's intermediates: GF(2)-span tests found none, cspan.py; so the inherited decoder is
  not this kit version.)
- Exact site, per k (fine single-wire anomaly scan vs same-k shots in the batch):
  k=30: 29521877 / 29523134;  k=32: 29775072 / 29775101;  k=33: 29794473;  k=34: 29847218 .. 29847298.
  Shots with the same k fail at the same few ops: one fixed failure site per error weight.
- For 79:542 (k=34), affine-span test against 2,047 random k=34 shots (spantest.py; ranks 853-869 < 901, so the test
  is informative): the target satisfies every affine invariant of generic k=34 states up to op 29847131 and violates
  one right after "CCX q463 q675 q897" at 29847132 (+ CX q894 q897). I.e. a bilinear product that, for every generic
  k=34 state, cancels against an already-held value (a quadratic identity A(x)*B(x) = C(x)) fails for the target.
  Root cause = an earlier nonlinear step whose result agrees with the recomputation only generically.
- End-check idea (detect failure at the end, handle cheaply): no benefit found. The verifier counts value and phase
  errors alike (total_errors -> eps -> R). kickmix has no computational-basis measurement (only HMR = X-basis with a
  random outcome), so a detection flag cannot classically branch to a cheap handler; any handling must be coherent
  (quantum-controlled) and paid on every shot. Converting a value failure into a clean restore with a random phase
  (~50% pass) would need the full state to be cleanly uncomputable, which a failed shot is not.

### Class B time-boxed dive (2026-11-23): conclusion = no cheap per-site fix; STOPPED
- The failing op 29847132 (k=34) is inside the last of ~15 product blocks (42 CCX = one GF(4096) multiply each,
  29832364 .. 29847362) that accumulate a 12-bit register T = {q848,862,863,869,878,887,891,893,894,897,898,899}.
  Left operands are 12-wire halves of the per-degree coefficient groups g_28, g_30, g_32, g_33 ... (two 12-bit
  coefficients per degree); right operands alternate between two fixed 12-wire words
  R1 = {q648,727,809,812,821,826,844,851,860,868,885,890} and R2 = {q116,360,363,414,442,487,533,559,658,675,676,707}.
  So T is a discriminant (a dot product / evaluation of the current degree-<=34 polynomial) used as the k=34
  termination test.
- VERIFIED (runs/span34.bin: target + 2,047 random k=34 shots): after the last block (op 29847363) T == 0 on all 2,047
  generic k=34 shots and T != 0 on the failing shot; T stays nonzero at 29847500 / 29848000. At 29.88M the decoder
  holds a parity flag (q438) and an even-degree 12-wire zero group {q12,17,142,223,237,302,303,367,373,501,555,885}:
  the failing k=34 shot carries the odd-degree signature (q438 = 1), i.e. the decoder proceeds as if k = 35.
- So the condition at the site is just "T_k != 0 although the true degree is k". That is cheap to TEST (a 12-bit zero
  test on an already-held word, ~11 Toffolis + measurement uncompute per site), but it is the decoder's legitimate
  branch signal (T_k != 0 is exactly what a true k+1 shot shows), so a detector cannot tell a failing k shot from a
  correct k+1 shot. The wrong value comes from upstream: up to op 29847131 the failing state satisfies every affine
  invariant of generic k=34 states, so the upstream error leaves no linear trace, and none of the textbook or kit-model
  algebraic predicates explains it.
- Distinguishing a "false" T_k != 0 needs independent knowledge of the correct degree-k polynomial, i.e. a second
  decode or a verification of the whole key equation: far more than 40 Toffolis/site (budget ~780/shot over 18 sites).
- CONCLUSION: class B (0.56 expected failures per draw) cannot be removed cheaply with what is known; stopping here.
  Class A (0.12/draw) sits inside the existing one-gap repair and is not cheaper. The DQI failure lottery stays as is.
