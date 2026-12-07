# inv36: 36-qubit invsqrt from rithvik's 37-q base

Goal: A < 37/36 × 1,647.8 ≈ 1,693 Toffoli-eq at Q = 36 (budget ≈ +45 Toffoli-eq).

## Base facts (measured)
- `base.kmx` = rithvik 37 q. Static expected Toffoli 1,405.5; rand-mode 1,406.31/shot (zero mode 1,329, one mode 1,467).
  T-like 13 (3.25), rotations 33 × 28.97 T / 4 ≈ 239 → A ≈ 1,647.8.
- Rotation price slope: halving min_margin costs 33×0.56/4 ≈ 4.6 Toffoli-eq.
- `base_c.kmx`: same circuit with all 2,767 depth-0 unconditional SWAPs removed by relabelling (logical wires), plus a
  final permutation. `sim.py check base.kmx base_c.kmx` PASS (all x, 5 modes).

## Width map (session 1)
- `widthmap.py`: busy = non-zero on some x in some mode (zero/one/rand), after each op.
- Width 37 at 10,262 of 60,767 ops in 357 runs; width 36: 13,407; 35: 10,305.
- Peak runs cover essentially the whole body: ops 7,000–52,000 (after NORM/ROOT, through the uncompute) plus
  the end 59,000–59,820 (k-unshift CSWAP ladder and the final 367-op CNOT network) and two tiny NORM windows
  (344–402, 1,863–1,889). No single "hot spot".
- Rotations (33) sit at ops 13,675–17,658, on an accumulator parity wire; T-like gates at 32,6xx–35,4xx.
  Toffolis before the phase ≈ 650, after ≈ 900.
- k (shift count 0..10) is kept in **3 wires (k mod 8)** through the body; k ≥ 8 is already absorbed by the data
  (flag absorption already done by rithvik). Early NORM keeps k as a thermometer (wires k≥1..k≥10).
- Functional redundancy (all 3.13M x, zero mode, `redund.py`): at every sampled peak time 10–14 of the 37 busy
  wires are functions of the other wires. Information slack exists everywhere; the question is the cost of the
  function (eviction = erase at t1 + recompute at t2).

## Ideas / costing
- Eviction primitive: wire w cold on [t1, t2]. If its value is quadratic in the other wires at t1, erase by HMR +
  Clifford (CZ/Z) fix-up = 0 Toffoli. Recompute at t2 costs rank/2 Toffolis of the quadratic form (affine: 0).
- Plan: span analysis (affine / quadratic) on all cold intervals that cover peak ops, then a set cover of the
  peak ops with minimum recompute cost.

## Session 1 results (2026-11-21)

### Tools written (all in this folder)
- `widthmap.py` (busy map, all x, 3 modes, ~75 s), `runs.py`, `runwire.py` (what opens/closes each peak run),
  `canon.py` (SWAP relabel → `base_c.kmx`), `snap.py` (sampled-lane change log: 3,072 x incl. x<600, rand/zero/one
  modes → `snap_c.npz`), `span.py` (affine / quadratic eviction test on cold intervals), `affall.py` (affine test on
  all 12,567 cold intervals), `support.py` (greedy minimal functional support + ANF), `redund.py` (exact functional
  redundancy, all x), `transient.py`, `kwires.py`, `pairdiff.py`, `semantic.py` (affine span over known quantities:
  n, s=isqrt(n), r, k, y_e = floor(2^e/√n)), `rankat.py`.
- Canonical frame: `base_c.kmx` 58,033 ops; width 37 at 9,420 ops in 357 runs (busy_c.npy).

### What the body holds (semantic probes, `semantic.py`)
- NORM (0–7,000): n = x·4^k built in place; k as thermometer then compacted.
- ~7,000–10,200: **non-restoring divider**, 7-bit divisor rows (wires q2,q4,q20,q0,q22,q6,q15 in canonical frame),
  ripple adds with a **ping-pong carry pair** (q9/q36): CX c a; CX c b; CCX a b N; CX c N; CX c a; CX a b; HMR c.
  The old carry is HMR-erased right after the new one is made; phase fix-ups are deferred.
- After the divider (10,300) and through the phase: quotient digits **y32 = ⌊2^32/√n⌋ bits 8..21** (14 wires, signed-digit
  form y_j ⊕ y_21), root bits **s2..s9** of s = isqrt(n), **k in 3–4 wires** (k0,k1,k2 + k3 during the phase), the
  rest (≈ 10 wires) not affine in n/s/r/k/y (remainder-type data).
- Phase 13,354–16,044 (canonical): 33 rotations on a parity accumulator; controls are products of k bits and digits.
- Uncompute 16,000–57,000 with deferred fix-ups (long runs of `Z w if b…` on recomputed carries).
- `HMR q6 b837` at 12,431 splits the tail into **two alternative branches**: `if b837` 53,252–54,351 (46 Toffolis)
  and `if ¬b837` 54,353–57,998 (44 Toffolis, contains the k-unshift CSWAP ladder and the final CNOT network + CCZ
  fix-ups). Only one branch runs per shot.

### Why the peaks happen
- 318/357 peak runs open with a CCX into a fresh wire and close with an HMR of an older wire (new AND/carry made
  before the old one is erased).
- **Baseline is the problem, not the transients:** at peak ops ≈ 35 of 37 wires are long-lived (busy span ≥ 1,000
  ops); in the phase stage (12k–16k), at 28k and at 42k the peak ops have 0 short-lived wires (all 37 long-lived).
- The ping-pong carry gadget needs a, b, old c and new c at once; an in-place variant would have to erase "a⊕c when
  b⊕c=1", which is not a whole wire, so it can't be MBU-erased. Ancilla-free (Cuccaro) costs +1 Toffoli/bit
  (≈ +112 in the divider alone). Dead.

### Eviction searches (all negative)
- Affine eviction (CNOT-only, 0 Toffoli) over **all** 12,567 cold intervals that cover peaks: 2 intervals, 7 peak ops
  covered of 9,420. The circuit is affinely tight.
- Quadratic eviction (erase with HMR + CZ fix-up, restore rank/2 Toffolis) on the top 300 intervals: 4 hits
  (w0 12,760–12,992; w20/w33/w4 35,500–36,600), ≈ 850 peak ops.
- Minimal functional support of long-held wires: 16–19 wires (sampled), i.e. these values are information-dense;
  recomputing them costs far more than 45.
- Exact all-x redundancy: at every sampled peak 10–14 wires are functions of the others (information slack exists),
  but none is cheap.

### Free fixes found (not built yet; not enough alone)
- k-unshift CSWAP ladder (56,282–56,686, 29 peak runs): the CSWAP control is a parity of thermometer wires computed
  into a fresh wire q33. Computing the parity in place into one of its own operand wires removes these peaks at 0 cost.
- The tail after the last CCX (56,687) is a CNOT network + CCZ fix-ups; postponing that CCX past the network costs
  0 Toffolis (CX u1 u2; CCX; CX u1 u2 trick), but is inside the `¬b837` branch, so lane-mixed rank tests mislead.

### Conclusion so far
A 36-qubit version needs one fewer **long-lived register bit across ops ≈ 7,000–57,000**, not local patches. Cheap
generic evictions (affine/quadratic/small support) do not exist. Candidate design levers (to cost next):
1. one fewer quotient digit or remainder bit in the divider, paid for with a better seed/rounding and the
   rotation margin (needs an exact integer model of rithvik's chain);
2. k compaction: k3 (k≥8) is a separate wire during the phase and late uncompute; absorb it everywhere;
3. recompute instead of store: the remainder-type wires during the uncompute.

### Register tracking (`track.py`, sample lanes, exact bit equality)
- Root bits s2..s9 (s = isqrt(n), s10 = 1) are held as plain wires from ~7,500 to ~53,000; **s9 alone is held
  ~7,500–53,000** (q15 → … → q32 from 36k). k0,k1 plain wires 13k–53k; **k3 (k ≥ 8) is a separate plain wire at
  12.5k–13.5k and 45.5k–53k**; quotient digits y8..y21 live ~10.3k–~22k.
- Candidate lever: s9 = [s ≥ 1536] is (almost) a threshold function of the quotient y (y ≈ 2^32/√n); exact only with
  remainder help near the boundary. Not costed yet.

## Next steps (session 2)
1. Exact integer model of rithvik's chain (NORM → ROOT (s, r) → seed/table → 14-digit divider → phase → uncompute) by
   probing stage boundaries; reproduce min_margin 36,584,657 from the model.
2. In the model, cost the levers that remove one long-lived bit over 7k–57k: one fewer divider digit/remainder bit
   (+ seed/rounding compensation, margin), s9 recompute from y, k3 absorption, recompute-vs-store of remainder wires.
3. Free local fixes to apply once a lever exists: in-place parity control for the CSWAP ladder; postponing the
   last CCX past the tail network.

## Session 2 (2026-11-21)

### Chain identification
- The body's root is **Q = isqrt(16·n)** (13 bits, Q12 = 1), as in Syed's lineage. Q bits sit in plain wires through the
  uncompute: `semantic2.py` finds Q4, Q6, Q8..Q11 at 28.5k–46k.
- Divider (7k–10.2k): the divisor is the top root bits s3..s9 (= Q5..Q11) on wires q2,q4,q20,q0,q22,q6,q15. Quotient
  digits d17..d8 appear one per ~110 ops from 8.05k to 9.1k (`track2.py`). Rows continue to ~10.2k with lower digits
  that are not exact bits of ⌊2^32/√n⌋. d18..d20 appear later (10.3k).
- **The phase is a 33-bit digital word:** rotation j has weight 2^-(j+3) half-turns, j = 0..32 (2^-3 … 2^-35), firing on
  bit j of the k-shifted word 2^k·(≈1/√n). The angles are LP-tweaked from exact powers of two (`rot37/full_*.npz`).
  So the "model output" is the extracted firing-bit matrix B (3.13M × 33).
- **Margin check:** the LP on B reproduces min_margin 36,584,657 exactly, and still does with a free constant offset
  (`lpdrop.py ""`).
- The integer recurrences are rithvik's own. Its error profile does not correlate with Syed's model (r = −0.04 at 35
  rows; Syed's model max 0.949) or with ThemBones' 39-q circuit (r = 0.10).
- Error budget (`budget.py`): max |err|/tol 0.9995. Per k: k=0 0.966, k=1 0.982, k=2 0.991, k≥5 ≥ 0.998. The minimum
  margin is reached for k = 0,1,2,3,5,6,7. Std of err/tol ≈ 0.25. The precision is fully used.

### Levers costed
1. **One fewer quotient digit / row: INFEASIBLE on precision.** Removing even the smallest rotation (weight 2^-36.3
   turns) and re-solving all other angles plus a free constant offset gives min margin −62,619,670. Removing the
   2^-35.2 one gives −187,623,769. Dropping the last divider digit is at least this bad. Making it fit would need the
   other errors cut by ~1e8 units (~16% of tol at max x).
   It would also only help while the digits live (~9k–25k), not 28k–57k.
2. **Recompute s9 from y: no.** s9 = [y32 ≤ 2,796,202] is exact, but needs all 22 bits of y32, and the digits below
   bit 8 are not exact y bits. The digits only exist ~8k–25k, while s9 is held to 53k. Each recompute would need a
   ≥ 20-Toffoli comparator. Doesn't cover the range.
3. **Absorb the k≥8 wire: partial only.** It is a plain separate wire only at 12.5k–13.5k and 45.5k–53k (about
   ≤ 1,000 of 9,420 peak ops). Elsewhere it is already absorbed.
4. **Recompute the remainder wires: no.** Minimal supports of 16–19 wires (session 1).
- Peaks in 28k–49k (reverse of the product/table work): baseline ~35 long-lived (Q bits, k0..k2, ~25 unidentified)
  plus 1–2 transient carries in recompute-for-fix-up chains (CCX into a fresh wire, conditional Z, chain continues).
  The phase fix-ups alone are Clifford, but the carry values feed the chain, so the transients are real.
- **No combination covers ops 7k–57k for ≤ 40 Toffoli-eq.** Nothing was patched, and the official verifier was not run.

### Assessment
36 q on rithvik's chain needs a redesign of the divider-family stages (divider, phase, product/table uncompute)
that is one wire narrower for the whole body: in effect a new generator. The precision budget is spent, and every
long-lived value is information-dense. Upside is ≈ +0.9% overall. I'd rate it a multi-day effort with low odds.
