# inv_gen: research for our own invsqrt generator (design document)

Status: IN PROGRESS (session 1, 2026-11-23). NEXT STEP: literature search, then tolerance-budget measurements.

## Session log
- S1: read verifier, inv36/inv36b/inv_fold notes, HANDOFF, Syed integer model (tools/invsqrt_rows.py), ThemBones sw_model header.
- S1 lit (partial): Khattar & Gidney "Rise of conditionally clean ancillae" (arXiv 2407.17966, Quantum 2025): n-bit
  incrementer and quantum-classical comparator with 3n Toffolis given log*(n) clean ancillae; dirty-ancilla variants 2x.
  Follow-up arXiv 2603.12917: comparators/incrementers with Theta(n) gates and provably minimal qubits (0 ancilla
  incrementer, 1 dirty ancilla comparator). Haner-Roetteler-Svore arXiv 1805.12445 (Newton / fast-invsqrt, qubit-heavy).
  Google's own paper on this competition: Khattar, Rubin, Gidney, Broughton, Low, Babbush, "Leveraging verifiable
  structure in quantum circuits ... agentic AI", arXiv 2610.23832 (Oct 2026): abstract read; HTML body NOT yet read
  (usage limit hit mid-fetch). NEXT: read arxiv.org/html/2610.23832v2 invsqrt section.
- S1 lit: arXiv 2610.23832 body read (Benchmark I section): reference = normalize (unary s), QROM-selected cubic seed,
  one Newton step, Z_POW per bit, uncompute; Q 260, 7,735 Toffoli, 37 rotations, worst rel err 2^-25.07. Paper gives NO
  details of Google's own improved invsqrt (commitment sha 4b98f38a...). Suggested directions only: simpler polynomial,
  better QROM coefficients, single polynomial. -> nothing usable beyond the reference.
- Other refs found: Thapliyal et al. integer division (arXiv 1809.09732; restoring 3n qubits); Gidney 2025 RSA
  (arXiv 2505.15917; approximate residue arithmetic, MBU); Chevignard-Fouque-Schrottenloher (ePrint 2024/222);
  Antelo-Lang-Montuschi-Nannarelli digit-recurrence reciprocal sqrt (DTU orbit); Ercegovac-Lang Digital Arithmetic ch.6.
- S1 tolerance (measured, tolbudget.py, all x, ideal words, 33 rotations, best constant offset):
  Y = 2^(m+10)/sqrt(n) rounded to m significant bits, phase = Y*2^(k-m-10):
  m=24 near: max err/tol 1.000, margin 0.33M -> rot 270.3 Toff-eq (infeasible in practice)
  m=25 near: 0.500, margin 352.8M -> rot 223.9 | m=25 floor (offset-opt): margin 311.1M -> 224.7
  m=26 near: 0.250, margin 487.1M -> rot 221.75 | m=26 floor: 223.9 (offset-opt 221.75)
  current 37q: margin 36.58M -> rot 239.1. So perfect precision is worth at most ~17 Toff-eq; tol(x) = 1..2 ulp of a
  25-bit word (relative 2^-24, uniform after normalization); halving margin costs 4.6 Toff-eq.
- S1 algorithm space (read): ThemBones FC generator (external/thembones_milestone-generators/invsqrt/src_dq18c/
  invsqrt_fc_gen.py) stages: NORM (binary k in 4 flags F0..F3, CSWAP shifts 16/8/4/2) -> ROOT (non-restoring root of
  n>>6, 8-bit Q, in place, root bits stored as remainder signs) -> CENTRE (delta = n - (8Q+4)^2) -> DIV1 theta =
  (delta<<5)/d (20 digits) -> DIV2 P = theta/d (20 digits) -> HO (higher-order term, merge to U8) -> MAIN (N = 2^35 +
  2^5 U8 divided by d = 2^8+2v+1, 9-bit divisor!, NR rows b=26..5 with feed, tail rows 4..0) -> END (27-slot word routed
  by k, rotations); inverse half = mirror. Its build log (record/stack_dq18c.log, measured by them): emit 40 wires ->
  relabel 39; final c639a045 mean Toffoli 1379.38 (zero 1327 / one 1425). So FC@39q has ~27 FEWER Toffolis than
  rithvik@37q (1406.31) but 2 more qubits. A(39q) ~ 1,615 Toff-eq vs A(37q) 1,646.69.
- Rebuildable: README says byte-for-byte rebuild with tools/f9_i1_stack.sh (Py3.13, numpy, scipy, numba, ~20 min).
- S1 measured (kwidth.py on work/tb_invsqrt/base.kmx = ThemBones 39q line): on k=0 lanes (x >= 2^20) width never
  exceeds 35; on k>=1 lanes 39. So FC@39 = 35 data/work + 4 k flags (binary F0..F3), the exact analogue of
  rithvik@37 = 34 data/work + 3 k wires (k>=8 absorbed). Full profile (widthmap.py, prof39.py): 24,621 ops, 1,493
  static Toffoli, rotations at ops 9,307-9,793 (36 Z_POW), ~700 Toffolis before the phase, width 39 at 3,305 ops
  spread over ops 2,000-22,000.
- Measured MBU fix-up overhead (one-mode minus zero-mode Toffolis, /2 = expected): FC 39q (1425-1327)/2 = 49;
  rithvik 37q (1467-1329)/2 = 69.
