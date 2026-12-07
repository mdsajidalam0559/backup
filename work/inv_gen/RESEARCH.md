# inv_gen: research for our own invsqrt generator (design document)

Status: research phase COMPLETE (session 1, 2026-11-23). Awaiting user review of the recommendation (section 6).
NEXT STEP (after user approval): Phase 0 of the build plan (section 7): rebuild ThemBones' FC generator byte-exact in
`work/inv_gen/fc/` (copy, `python -I`), then run the Phase-1 measurements.
Raw session log with intermediate notes: `RESEARCH_log_s1.md`. Tags: **[M]** measured here or in the named file,
**[R]** read in a source, **[E]** my estimate.

Scripts in this folder: `tolbudget.py` (ideal-word tolerance budget, all x), `sim.py` + `widthmap.py` (copies from
`../inv36/`; exact busy-wire map), `prof39.py` (Toffoli/width per op window), `kwidth.py` + `kwin.py` (width split by
k class; `kwidth_res.npz`, `busy39.npy`).

---------------------------------------------------------------------------------------------------------------------
## 0. Bottom line

1. Every competitive public line uses the same family: **normalize (x -> n = x*4^k, k in flag wires) -> short exact
   root -> series correction -> in-place non-restoring division by a short divisor -> phase on the quotient word,
   routed by k -> mirror uncompute with MBU and deferred fix-ups.** Nothing in the literature beats this family for
   Q*C at this size: Newton/polynomial methods (Google's reference, Häner et al.) need 5-7x more Toffolis and 7x the
   qubits; phase-gradient and polynomial-in-phase tricks cost qubits or rotations we cannot afford (section 2).
2. The width is set by **data + idle k wires**, in both frontier circuits **[M]**:
   rithvik 37q = 34 data/work + 3 k wires; ThemBones FC 39q = 35 data/work + 4 k flags.
   FC is the cheaper arithmetic: 1,379.38 mean Toffoli vs 1,406.31 **[M]**, best A = 1,614.80 vs 1,646.69 Toff-eq.
3. The precision budget is spent and there is no profitable "cruder approximation": perfect precision would save at
   most 17 Toff-eq of rotation cost, and every halving of the margin costs 4.6 Toff-eq (section 3).
4. **Recommendation: fork ThemBones' FC generator** (full Apache-2.0 source, rebuilds byte-exact, has a register
   allocator with a `cap` knob) and port rithvik's two width tricks onto it: k in 3 wires (absorb [k>=8]) and one data
   wire fewer in the MAIN-divider windows. Target 37q at A <= 1,640 (+0.05 to +0.11 score), stretch 36q at
   A <= 1,670 (+0.17 to +0.25). Odds [E]: 37q win ~40%, 36q win ~15%, 35q <5%. Effort [E]: 1-2 weeks of agent
   sessions to a 37q verdict, 2-4 more for 36q.

---------------------------------------------------------------------------------------------------------------------
## 1. Algorithm space: what the existing lines do, and where qubits and Toffolis go

Break-even against our current file (cost 60,927.58) **[M from official numbers]**: A < 1,603.36 at 38q,
**1,646.69 at 37q, 1,692.43 at 36q**, 1,740.79 at 35q. Score sensitivity [M arithmetic]: 1 Toff-eq = 0.0067 at fixed
Q; 1 qubit at fixed A = 0.299. Examples: 37q@1,630 +0.11; 37q@1,640 +0.05; 36q@1,660 +0.21; 36q@1,690 +0.02;
35q@1,700 +0.26.

### 1.1 Common skeleton (all three lines)
- **NORM**: k = number of leading zero bit pairs (0..10), n = x*4^k in [2^20, 2^22). 1/sqrt(x) = 2^k/sqrt(n). n does
  NOT determine x (x=1 and x=4 both give n=2^20), so k must be carried to the phase and to UNNORM. Binary shift stages
  16/8/4/2 move 6+14+18+20 = 58 bits (FC: 58 CSWAP + flag ANDs, about 74 Toffolis a direction [R st_norm]).
- **ROOT**: exact in-place digit-by-digit root of the top of n (Syed/rithvik: Q = isqrt(16n), 13 bits; FC: 8-bit root
  of n>>6). Root bits replace consumed pairs, the remainder stays in place.
- **Series correction**: 1/sqrt(n) = (2/d)(1 + 4 delta/d^2)^(-1/2), d ~ 2*sqrt(n) from the root, delta = remainder.
  The correction is computed into a dividend word U (Syed: 128-row table C(v) times the 10-bit remainder; FC: two
  short divisions theta = delta/d, P = theta/d plus a higher-order stage; rithvik: ROOT-EXT root digits + PRE-DIV
  product work).
- **MAIN division**: non-restoring, in place: dividend bits are consumed top-down as feed, quotient sign digits take
  their wires. Divisor is short (Syed 13 bits, FC 9 bits, rithvik rows use Q5..Q11 = 7 bits). Late rows use a truncated
  divisor ("tapered" rows).
- **PHASE**: the quotient word (FC 27 slots, rithvik ~23 wires y12..y34) is routed by k (CSWAP ladder or firing-parity
  accumulator) onto 33 fixed rotations of weight 2^-4..2^-36 turns (+ Clifford/T for 2^-1..2^-3).
- **Uncompute**: mirror of the forward chain, with measurement-based uncomputation (HMR) of ANDs/carries and Clifford
  fix-ups deferred to the moment the erased value reappears as a wire.

### 1.2 Per-line budgets
| line | Q | mean Tof | A (Toff-eq) | width split | source |
|---|---|---|---|---|---|
| Syed 46q (321aff83) | 46 | 1,511.57 | ~1,743 | 22 data-ish + 4 flags + 13-bit table output + ... | KB §5.1 [R] |
| ThemBones FC 39q (c639a045 / +our cut / +LEND29) | 39 | 1,379.38 | 1,616.80 / 1,615.30 / **1,614.80** | **35 data + 4 k flags** | this session [M] |
| rithvik 37q (d2148a7c -> bb676b95) | 37 | 1,406.31 | **1,646.69** | **34 data + 3 k wires** | inv36b [M] |

Syed 46q stages [R KB §5.1]: NORM 51+43, ROOT 96+96, LOAD (128-row table) 56+71, COEF/SEED/PROD ~389, DIV 270+323
(24 rows), PHASE 105 (33 rot, 63 CSWAP).

rithvik 37q stages [M, ../inv36b/NOTES.md, static Toffoli]: NORM 46 | ROOT 97 | ROOT-EXT 101 | PRE-DIV 136 | DIVIDER
229 | CONVERT 34 | PHASE 95 | UNDIV-A 256 | GAP+UNDIV-B 71 | UN-PRE/EXT 302 | UNROOT 96 | UNNORM 90 = 1,553
(forward ~643, phase 95, reverse ~815). Peaks: 357 runs at width 37, 317 of them opened by a CCX into a fresh wire;
DIVIDER 153 runs, UNDIV-A 92. At the phase: Y word 21-23 wires, Q4..Q7 (4), ~4 unidentified garbage, k 3-4, work 2-3.
Its CONVERT stage folds the divisor's top bits Q8..Q11 into the top quotient bits (~7 Toffolis) - one of the two
tricks FC lacks.

ThemBones FC 39q [R invsqrt_fc_gen.py docstring; M this session on work/tb_invsqrt/base.kmx]:
NORM (binary k in F0..F3) -> ROOT (8-bit root of n>>6) -> CENTRE (delta = n - (8Q+4)^2) -> DIV1 (20 digits) ->
DIV2 (20 digits) -> HO (higher-order, merge to binary U8) -> MAIN (N = 2^35 + 2^5 U8 over d = 2^8+2v+1; 27 rows) ->
END (27-slot word routed by k, 33 rotations + wrap features); inverse = mirror. Measured: 24,621 ops, 1,493 static
Toffoli, rotations at ops 9,307-9,793, ~700 static Toffolis before the phase. Width 39 at 3,305 ops; the k=0-lane width
peaks at 35 exactly where the k>=1 lanes peak at 39, concentrated in ops 6,000-9,000 (forward MAIN, ~800 peak ops) and
13,000-17,000 (its mirror, ~1,600 peak ops) [M kwin.py]. Their own emit log: 40 wires before relabel, 39 after
[R record/stack_dq18c.log].

Measured MBU fix-up overhead (expected Toffolis spent in outcome-conditioned blocks = (one-mode - zero-mode)/2):
FC 49, rithvik 69 [M]. This is a secondary Toffoli lever (section 4, candidate C).

---------------------------------------------------------------------------------------------------------------------
## 2. Literature (what applies, what does not)

| source | relevant content | use for us |
|---|---|---|
| Khattar, Rubin, Gidney, Broughton, Low, Babbush, "Leveraging verifiable structure in quantum circuits to find more efficient compilations with agentic AI", arXiv:2610.23832 (the competition paper) | Benchmark I reference: unary normalize, QROM-selected cubic seed, one Newton step, Z_POW per output bit, mirror uncompute. **Q 260, 7,735 Toffoli, 37 rotations, worst rel. error 2^-25.07.** Says they found big improvements internally but gives no details (commitment sha 4b98f38a...). Suggests simpler/single polynomials. | Confirms the spec (tol = 2^-24/sqrt(x) relative). Nothing beyond the reference. |
| Häner, Roetteler, Svore, "Optimizing quantum circuits for arithmetic", arXiv:1805.12445 | Reversible fixed-point inverse sqrt (Quake-style seed + Newton), piecewise polynomials, pebbling of Newton iterations | Newton needs several multiplications of ~25-bit words (~600 Toffolis each) and qubits growing per iteration: 5x over budget. Rejected. |
| Bhaskar, Hadfield, Papageorgiou, Petras, "Quantum algorithms and circuits for scientific computing", arXiv:1511.08253 | Newton circuits for 1/x, sqrt, 1/sqrt in fixed point | Same verdict as above. |
| Gidney, "Halving the cost of quantum addition" (Quantum 2018) | temporary logical-AND: n-bit add = n-1 Toffolis, AND uncompute by measurement (0 Toffoli) | Already the base primitive of all frontier circuits. |
| Gidney, "Windowed quantum arithmetic" (arXiv:1905.07682) | table lookups replace controlled additions | Lookups need an output register (~13+ qubits, the reason Syed is 46q). Rejected for width. |
| Khattar & Gidney, "Rise of conditionally clean ancillae", arXiv:2407.17966 (Quantum 2025) | n-bit incrementer / quantum-classical comparator with 3n Toffolis and log*(n) clean ancillae; dirty-ancilla versions 2x Toffolis | Tool for erasing a wire by an affine/comparator recompute without a clean ancilla; useful in the peak windows where no wire is free. Follow-up arXiv:2603.12917: comparators/incrementers with minimal qubits (0 ancilla incrementer, 1 dirty ancilla comparator). |
| Thapliyal, Muñoz-Coreas, Varun, Humble, "Quantum circuit designs of integer division optimizing T-count and T-depth", arXiv:1809.09732 | restoring (3n qubits) and non-restoring (2n+1 ancillae) dividers | Far wider than the in-place feed/digit dividers already used. |
| Gidney, "How to factor 2048 bit RSA integers with less than a million noisy qubits", arXiv:2505.15917; Chevignard-Fouque-Schrottenloher, IACR ePrint 2024/222 | approximate (residue) arithmetic: compute only the output bits that matter, accept bounded error, uncompute by MBU | The same philosophy the frontier invsqrt circuits already use (approximate in-place chain + MBU + deferred fix-ups). No direct transplant: our output must be a 26-bit-precise word, not a few bits. |
| Ercegovac & Lang, *Digital Arithmetic* ch. 6; Antelo, Lang, Montuschi, Nannarelli, "Low latency digit-recurrence reciprocal and square-root reciprocal" (DTU) | digit recurrence for 1/sqrt needs residual + partial result + x*S registers | Needs ~3 wide registers (n, P = nY, residual): ~95 qubits. Rejected. |
| Mixed fallback synthesis, arXiv:2203.10064 | the rotation price 0.56 log2(1/eps) + 5.3 | Fixed by the verifier. |

Techniques considered for the phase and rejected, with numbers [E unless stated]:
- **Phase-gradient addition** (add the word into a b-qubit gradient register, b-1 Toffolis, no rotations): needs a
  ~36-qubit gradient register. Rejected.
- **Polynomial evaluated directly in phase**: each distinct-weight monomial of input bits needs its own rotation
  (7.24 Toff-eq each); a quadratic in 22 bits has ~230 monomials. Rejected.
- **Two-pass phase (Y = Y_hi + Y_lo phased separately)**: rotations 33 -> ~46 (the k shift spreads each part over 10
  extra weights) = +94 Toff-eq, ~2 qubits' worth; and Y_lo still needs a full-precision computation. Rejected.
- **No normalization (fixed-point 1/sqrt(x) directly)**: the 2^11 dynamic range costs ~11 extra bits in every register.
  Rejected.
- **Divisor-free reciprocal (Goldschmidt / table seed)**: table output register + products. Rejected for width.
- **Rotation count**: weights 2^-4..2^-36 are all needed (large x need 2^-36, small x need 2^-4), so 33 is minimal for
  a digital word.

---------------------------------------------------------------------------------------------------------------------
## 3. The tolerance budget (Q3)

Verifier [R]: target = round(2^64/sqrt(x)) in 2^-64-turn units; tol(x) = floor(2^65/sqrt(x)) >> 25 = 2^-24/sqrt(x)
turns, i.e. **a uniform relative 2^-24**. After normalization that is 1 to 2 ulp of a 25-bit word, or 2 to 4 ulp of a
26-bit word. Rotation budget: eps = pi * min_margin / 2^64 / 33; tol at max x = 6.21e8 units.

Ideal words (exact integers, all 3,133,452 x, 33 rotations, best constant offset) [M `tolbudget.py`]:
| word | max err/tol | min margin | rotation Toff-eq |
|---|---|---|---|
| 24 bits, round-to-nearest | 1.000 | 0.33M | 270.3 (unusable) |
| 25 bits, nearest | 0.500 | 352.8M | 223.9 |
| 25 bits, floor (+offset) | 0.999 (0.50) | 0.80M (311.1M) | 264.5 (224.7) |
| 26 bits, nearest | 0.250 | 487.1M | 221.75 |
| **current 37q (approximate 23-26 bit chain)** | 0.9995 | 36.58M | 239.0 |

Margin price [M arithmetic]: margin fraction f of tol(max x) -> rotation Toff-eq: 0.78 -> 221.8; 0.5 -> 224.8;
0.25 -> 229.4; **0.059 (now) -> 239.0**; 0.03 -> 243.5; 0.01 -> 250.8; 0.001 -> 266.2.

What this means:
- **Perfect precision is worth at most 17.3 Toff-eq** (239.0 -> 221.75), about 0.4 of a qubit at 37q.
- **Cruder approximations do not pay**: removing the smallest rotation or the last divider digit drives the margin to
  -62.6M (already measured in ../inv36, exact LP re-solve). Spending the remaining 6% of tol costs +4.6 Toff-eq per
  halving, while a divider row is worth ~16-20 Toffolis fwd+rev [E] and moves the error by ~1 ulp: one row less is
  infeasible, one row more saves at most ~13. The 37q's operating point (max err/tol 0.9995, LP-optimal angles,
  std err/tol 0.25) is at the optimum of this trade-off.
- **"Correction in the phase" does not help**: extra rotations cost 7.24 Toff-eq each, and the k shift spreads every
  correction bit over up to 11 weights. Correction terms belong in the dividend feed (as all lines do).
- Tolerance is k-independent after normalization, so there is no k-class to exploit.

---------------------------------------------------------------------------------------------------------------------
## 4. Candidate designs (Q4), ranked

Width model used below [M decomposition, E projection]: Q = data/work width + k wires. Every candidate must remove
data wires in the MAIN-divider windows and their mirror (FC ops 6k-9k and 13k-17k; rithvik 7k-10.3k and 17.6k-27k),
where the width is set by divisor + remainder window + quotient digits + unconsumed feed.

### A. FC fork + rithvik's width tricks (RECOMMENDED)
Base: ThemBones FC generator, 39q, A 1,614.80 [M]. Levers:
- **A1. k in 3 wires** (absorb F3 = [k>=8], the 63 inputs x < 64, into the data, as rithvik did). 39 -> 38.
  Cost [E]: +5..15 Toffolis (a marker on a data pattern that is constant on n = 0 mod 2^16, set after NORM and read
  at END/UNNORM). Mechanism to design; rithvik's file is the existence proof.
- **A2. one data wire fewer in MAIN and its mirror** (35 -> 34). Candidate mechanisms, cheapest first:
  (a) deferred materialization of the top quotient digits (they are nearly functions of v; rithvik's CONVERT puts
  Q8..Q11 into the top Y bits for ~7 Toffolis); (b) MBU-erase of one long-lived garbage wire per peak run with the
  fix-up deferred to the mirror, as rithvik does; (c) conditionally-clean-ancilla rewrites (Khattar-Gidney) of the
  CCX-into-fresh-wire steps where a wire is affine/comparator-recomputable; (d) word slots 27 -> 26 if FC's error
  model allows (test with `invsqrt_sw_model.py` + LP before anything else).
  Cost [E]: +10..30 Toffolis. 38 -> 37.
- Result [E]: **37q at A ~1,630-1,650** -> cost 60,310-61,050, score +0.11 to -0.02. P(beats ours) ~40%.
- **Stretch A3: 36q** = one more data wire (34 -> 33), which neither public line has shown. A ~1,650-1,700 ->
  +0.25 to -0.01. P ~15%.
- Risk: medium. The generator, its kit (alloc/free, add/fadd, AND compute/erase), the all-input checker and the
  pipeline exist and rebuild byte-exact; all new work is in two stages (NORM/END for A1, MAIN for A2).

### B. Re-derive rithvik's chain in our own generator, then cut a wire
Base: rithvik 37q (no source). Stage map and partial semantics exist (../inv36, ../inv36b): Q = isqrt(16n),
S ~ 2^14 sqrt(n) (25-bit, approximate low bits), 7-bit divisor rows, CONVERT. Unidentified: PRE-DIV (136 Toffolis) and
~4 garbage wires. Needed for 36q: one data wire fewer over ops 7k-49.5k (inv36b: no local lever exists).
Result [E]: reproduce 37q at A ~1,640-1,660 first (no gain), then 36q at A ~1,680-1,720 (-0.1 to +0.04).
P(36q win) ~15%. Risk: high (reverse engineering first; 2-3 weeks before any gain is possible).

### C. Toffoli-only improvements at 37q (no width change)
Targets [M sizes]: MBU fix-up overhead 69 expected Toffolis (vs FC 49); NORM+UNNORM 136 static; rotation margin
<= 17. Realistic gain [E] 5-20 Toff-eq = +0.03 to +0.13; only reachable inside a generator (inv37 exact edit search on
the binary found nothing). Best done as part of A or B, not alone.

### D. From-scratch "13-bit root + truncated-divisor division with quotient-driven feed" (long shot)
Same family, our own register plan: exact 13-bit root, ~12 Newton root digits (ROOT-EXT), main division over the top
7-9 divisor bits, the low divisor part entering as a tapered product of quotient digits and S_low in the feed, then
CONVERT. Primitive-cost estimate [E]: forward ~640 (NORM 46, ROOT 97, EXT ~170, DIV + feed ~330), total ~1,400 =
rithvik's. No width advantage can be shown on paper: the width is decided by register allocation, which would need an
allocator/pebbling optimizer we do not have. P(36q) ~10%; effort largest.

### Rejected (numbers in section 2/3): Newton/polynomial seeds, table reciprocal, phase gradient, two-pass phase,
polynomial-in-phase, no-normalization, digit-recurrence 1/sqrt, k markers in n's trailing zeros (the body consumes all
n bits before the peak windows), cruder approximation + rotation correction.

---------------------------------------------------------------------------------------------------------------------
## 5. Why k is the most expensive idle data, and why it is hard
- k is not a function of n (x = 1 and 4 share n), so it must survive from NORM to the phase and to UNNORM [M fact].
- Its conditional entropy given n is small (k > 0 only if n = 0 mod 4; k >= 4 only for x < 2^14 = 0.5% of inputs), so
  information-wise ~1 wire would do; but every stage after CENTRE consumes all bits of n, destroying the trailing-zero
  structure that could hold it (KB: flag packing closed for 46q; inv36b L2: no marker slot in rithvik's body).
- So 3 wires is the practical floor; 2 wires needs a body designed to keep a provable marker slot (a data wire constant
  on n = 0 mod 256 at every body time). That is the only route to 35q I can see; P < 5%.

---------------------------------------------------------------------------------------------------------------------
## 6. Recommendation
Candidate **A (FC fork)**. Reasons: (1) best arithmetic of the public lines (A 1,614.80 at 39q, 32 Toff-eq below
rithvik's) gives a 32 Toff-eq allowance for the 2 wires to 37q and 78 for 3 wires to 36q; (2) full source, own kit
and byte-exact rebuild, so the first week is engineering, not reverse engineering; (3) both needed width tricks are
proven to exist by rithvik's file (k in 3 wires; 34 data wires).
Expected value [E]: 0.40 * ~0.07 + 0.15 * ~0.2 ~ +0.06 score, with the upside of +0.2..0.25 (36q). Downside: time.

---------------------------------------------------------------------------------------------------------------------
## 7. Build plan for A
Phase 0 (0.5 day): copy `external/thembones_milestone-generators/invsqrt/` into `work/inv_gen/fc/`, install numba in a
venv copy, rebuild c639a045 byte-exact (`tools/invsqrt_fc_s19stage.py`, `tools/f9_i1_stack.sh q18 dq18c ...`, VERIFY
unset). Then apply our cut and LEND29 (work/stack/edit_almond.py) to confirm A 1,614.80.
Phase 1 (1-2 days, measurements, no circuit change):
 - per-wire occupancy at the MAIN peaks on k=0 lanes with semantic labels (as ../inv36b did): which of the 35 wires
   are feed, window, quotient, v, garbage, work;
 - FC error model (`invsqrt_sw_model.py selftest`) + LP: is the 27th slot needed? margin with 26 slots;
 - list every place F3 is read (NORM, END routing, UNNORM).
Phase 2 (3-5 days): A1 (absorb F3) -> 38q build; A2 -> 37q build. Each build: generator -> kmx -> exact all-x check.
Phase 3 (1-2 weeks, only if Phase 2 lands at A <= 1,640): 36q attempt.

Verification ladder for every build:
 1. integer model per stage (numpy, all 3,133,452 x) - FC's `test N stage` references;
 2. exact all-x bit-sliced simulator, 5 outcome modes (zero, one, rand x3): x restored, scratch clean, phase equal to
    the model, mean Toffoli (`work/inv36/sim.py`, `work/tb_invsqrt/sim.py`);
 3. rotation-angle LP re-solve (`work/tb_rot/extract.py` + `lp.py`, `work/rot37/lp37.py`) for the new firing matrix;
 4. official verifier on two salts (`data/verifiers/invsqrt/verify_submission_invsqrt.py --max-workers 4`, ~7 min each).
No submission without explicit user approval.

Effort [E]: Phase 0-2 about 1-2 weeks of agent sessions (to a 37q verdict); Phase 3 another 2-4 weeks. Deadline
2027-01-20 leaves room for both, but not for B and A in sequence.

## Open questions for the user
1. Approve A (FC fork) or prefer B (rithvik re-derivation)?
2. OK to install numba into a separate venv for the FC rebuild?

---------------------------------------------------------------------------------------------------------------------
## BUILD phase (approved 2026-11-23: plan A). Progress log is in BUILD.md.

- 2026-11-23 build-phase update: Phase 0 byte-exact (c639a045). A1 (k in 3 wires) in FC is a NO-GO: rithvik's trick is a
  saturating 3-wire k code + a data marker re-extracted by ONE Toffoli; in FC the injected marker needs a ~8-10-AND
  quadratic to re-extract (and FC's generator cannot emit it). Odds revised: 37q win ~10%, 36q ~5%. Details: BUILD.md.
