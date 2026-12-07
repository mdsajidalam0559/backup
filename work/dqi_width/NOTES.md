# dqi_width: make tonylica's 900-q DQI use 899 qubits

Base: work/v10/stage/dqi.kmb (sha 4b572141...). "VERIFIED" = measured by exact tool/sim; "EST" = estimate.

## Facts
- Q definition (VERIFIED): verifier uses `circuit.num_qubits`; kickmix returns max qubit id + 1
  (test: circuit using q0,q5,q9 -> num_qubits 10). So target = no qubit id >= 899 anywhere; wires can be reused freely.

## Log
- Peak structure (VERIFIED from exact-ANF idle-zero intervals ../tb_dqi/tony/anf3.iv, peaks.py -> peaks_anf3.npy):
  4,918 maximal op ranges with 0 free wires, 4,695,394 ops total. Range lengths: median 6, p90 37, p99 5,075,
  max 1,116,450 (20536786..21653236). Repeated motifs (e.g. lengths 84/117/209/952/~1390 at 20.137M, 21.817M,
  21.866M...) => peaks sit in repeated subroutines. Ops with 1 free wire: 278k; 2: 136k.
  ANF zero test is conservative (opaque atoms may hide zeros), so true peak set is a subset of this.
- Cost implication: ~4.9k ranges, budget ~700 Toffolis/shot => cover must be mostly 0-Toffoli (linear-span
  CX uncompute/recompute of an idle wire) or one eviction spanning many ranges.
- sim/wsim.c (psim + WSIM_CK checkpoint list -> GF(2) rank of {1} U {900 wire values} over 2048 sampled shots:
  k uniform 18..35 plus 4/22 uniform-syndrome shots; seed 7). Full run 2.6 min. runs/all.ck: 9,439 checkpoints
  (a+1 and b-1 of every peak range). Result (sampled => an upper bound on true linear dependencies):
  5,044 checkpoints rank 901 (NO linear dependency at that moment), 3,442 have 1 dependency, rest more.
  Example: GF-multiply output fan-out (20140550..) writes CX copies into freshly allocated wires early -> copies
  are linearly dependent -> freeable with CX only (0 Toffoli).
  => pure "free a dependent wire at the peak moment" covers only ~half the checkpoints.
- Next idea: idle-wire eviction. w untouched over [t1,t2] containing peak(s), w in GF(2) span of other live wires
  at t1 and at t2 => uncompute by CX at t1, recompute by CX at t2: 0 Toffoli, even if w is NOT in span at the peak.
- Linear idle-eviction (cover.py over runs/red2_*.bin = redundancy at range boundaries + every 5000 ops, 23,790
  checkpoints): only 60 of 4,918 ranges coverable. Live sets are almost always linearly independent. DEAD END
  for linear-only cover.
- Structure (VERIFIED): 840 syndrome-register wires + 60 ancillas (runs/anc.npy). Scan (Chien) loop 37.47M-42.98M
  holds 4,046 of the peak ranges: each iteration = 12-literal zero-test chain (10 CCX ancillas) + CCZ with masked
  parity, under PUSH if b49158. During the loop 890 wires are nonzero; 50 wires are idle (untouched) from
  ~36.135M to ~42.45M (runs/idleseg.txt: segments covering ranges 268..4293), e.g. q54,q188,q3,q16,q19,q46,...
  No wire depends only on classical bits (A/B run with equal E bits, different syndromes).
  Executed-Toffoli count is identical for valid vs uniform syndromes (depends only on classical bits).
- Plan: evict ONE of the 50 idle stored bits across the loop. If v = bilinear/low-rank quadratic of wires present
  at t1 and t2: uncompute = HMR + conditioned CZs (0 Toffoli), recompute = rank(Q) Toffolis (<=12 for a GF(2^12)
  product bit). Need provenance of the 50 values.
- ltrack.c/ltrack2 (exact windowed linear tracker): the 50 loop-idle wires are linear in the 35.8M/36.05M/36.12M
  state but never in span of the other wires at T1=36.135M (state is an invertible linear image) -> no cheap
  quadratic recompute either. Stored values are "deep".
- KEY IDEA (EME = early-measurement eviction, 0 Toffoli): R=(q3,q16,...) is idle 36.135M..42.889M except
  `Z q if b` fixups at 42.4527M, then zeroed purely by `CX x -> R` ops (~42.8896M..). So: HMR R_i -> fresh bit m
  right after its last touch; replace every later `CX x -> R_i` by `Z x if m` (same position/condition context),
  fold `Z R_i if c` into `BIT_INVERT m if c`. Phase: kick (-1)^{mR} is cancelled because R = sum of the x_t
  (exact: ANF says R is zero after the CX tail). Frees the wire for the whole loop. HMR-ending tails: measure
  early into the same bit, replace intervening CX-into-w by Z x if m.
- sim/eme.c classifies each idle segment's tail (ops on w from its next touch until w is ANF-zero):
  LIN 383, HMRE 25, BAD 451,618 (runs/eme.txt). EME windows cover only 32 of 4,918 ranges. R's tail is BAD:
  R accumulates more CX (42.8M-46.7M) and is used as a CX control at 46703124 (not an uncompute).
- Loop iteration anatomy (VERIFIED by dump + ANF intervals): first chain (PUSH if b49158) = 10 CCX ancillas,
  then CCZ(a10, ~x12, q688); q688 is never ANF-zero (a register slot with the masked parity XORed in place).
  So at every iteration: 840 register slots + 50 idle stored + 10 chain = 900. Only 57 wires touched per
  iteration; registers rotate via classically-conditioned SWAPs (CX x3 if b).
  Any per-iteration fix costs >= ~0.5 Toffoli (Gidney AND-uncompute without its parent => CCZ fixup at p=1/2)
  => ~2,000/shot over 4,026 iterations: over budget (700).
  => Loop must be covered by ONE eviction spanning ~36.14M..42.45M of a stored/idle value with a cheap recompute.
- Running: ltrack2 with T0 in {35.0M,35.35M,35.5M,35.65M} -> runs/lt2_<T0>.txt: is a loop-idle value quadratic in
  T0-linear forms whose row space is in span at T1 and T2? Then cost = Qrank/2 Toffolis (uncompute free).
- ltrack2 results (runs/lt2_<T0>.txt), the 50 loop-idle values:
  T0=35.0M/35.1M/35.2M: ~40-95 products, factors themselves nonlinear (depth >= 3).
  T0=35.3M: quadratic in T0-linear forms, Qrank 48 (=24 Toffolis), but 0/48 factor rows in span of the other wires at
  T1=36.135M and at T2=42.45M; lfull 0. T0>=35.35M: linear in the T0 state, never in span at T1/T2.
  => no cheap (re)compute; the factor data is destroyed before the loop. Recompute would need re-deriving
  35.0M..36.1M data (EST thousands of Toffolis).
- wsim WSIM_SAMECL=1 (all shots share E bits and HMR outcomes, so classically-conditioned linear relations show up
  as plain dependencies): 406 loop checkpoints (every 20th iteration, 2 points each, seeds 7 and 8): rank 901
  (no relation even with classical coefficients) at 113/203 iterations (seed 7), 116/203 (seed 8).
  Relations that exist depend on the classical configuration.
- Chain Toffoli execution rate (wsim exec counts, 2048 shots): 0.998-0.999 per iteration; loop = 44,225 Toffolis/shot.

## MILESTONE 1 CONCLUSION (2026-11-23)
- Q = max qubit id + 1 (VERIFIED). Peak = 4,918 ranges / 4.70M ops (VERIFIED, exact ANF zero intervals).
- 4,046 ranges (82%) are the Chien-loop iterations: at every iteration 840 register slots + 50 idle stored values
  + 10 chain ancillas are live. Cheapest cover found: per-iteration chain rewrite that drops one ancilla
  (HMR a9 right after a10 is formed, Clifford fixup CZ(a8,~x10); a10's later uncompute then needs
  CCZ(a8,~x10,~x11) if m10, executed with p=1/2) = +0.5 x 4,026 x 0.998 ~= +2,010 Toffolis/shot (EST, not built).
  Break-even is ~700 => net cost factor (899/900)^2 x (1+2010/316131) = 1.0041, i.e. WORSE by ~0.41%.
  Non-loop: ~870 ranges in ~49 clusters, ~760 rank-901 checkpoints; not costed (moot given the loop).
- Recommendation: do not build an 899-q variant of this circuit. A narrower DQI needs a different scan-loop design
  (e.g. one fewer live stored value across the loop, decided where 35.0M-36.1M produces the 50 stored bits).

## NEXT STEP (if resumed)
- Nothing to build. Optional: cost the cheapest eviction of one stored value by re-deriving it after the loop
  (needs the 35.0M-36.135M block's structure), only if someone wants a precise lower bound.
