# own/: our own invsqrt generator (user decision 2026-11-23: option 1)
Target: 36q at <= ~1,692 Toff-eq (stretch), or 37q < 1,646.69 (intermediate win). Structure: rithvik-style saturating
3-wire k code + 1-Toffoli k>=8 extraction; FC-style arithmetic (short divisor rows, wire lending, solver fix-ups).
Rules: own code; FC/Syed-derived formulas keep Apache attribution (see ../fc/NOTICE); rithvik's gates are NOT copied.
Python: ../../../.venv/bin/python (numpy) for models; ../../../.venv_fc/bin/python for FC tools.
Milestones to report: (1) SPEC + integer model passing all x + budget; (2) first full emitted circuit + exact check;
(3) official verifier.

NEXT STEP: parameter scan with own/model.py (root bits m, word bits w, series order, feed precision) -> pick the chain
whose MAIN width m + (m+3) + feed fits 33 data wires; then write SPEC.md stage table.

## Log
- 2026-11-23: width rule of thumb for an FC-style in-place MAIN (non-restoring, feed consumed as digits appear):
  MAIN data width ~ v (m) + window (m+3) + feed (~w-(m+1)) ~ m + w + 2. FC: m=7, w=26 -> 35 (measured 35 on k=0 lanes).
  rithvik uses a ~24-25-bit word (y12..y35) with LP-tuned rounding. So the 33-data-wire target needs m + w <= 31,
  e.g. m=6,w=25 or m=5,w=26 [E]. The cost is more series terms in the pre-MAIN stages (u ~ 2^-(m+1)).
- 2026-11-23 own/model.py (ideal series, U rounded at 2^(m+1), Y = round(N/d)) scan [M, all x, offset-opt]:
  m=7 w=26 J=4: max err/tol 0.372, rot 222.87, feed 20 | m=7 w=25 J=4: 0.748, 227.72, feed 19
  m=6 w=25 J=3: 0.754, 227.88, feed 19 | m=6 w=25 J=4/5: 0.743, 227.64, feed 20 | m=5 w=25 J=5: 0.744, feed 21
  m=5 w=26 J=5: 0.373, 222.85, feed 22 | m=6 w=24 J=4: 1.491 (infeasible).
  Width formula m+(m+3)+feed overshoots FC by 2 (FC m=7,w=26 -> 37 vs measured 35); calibrated estimates:
  m=6 w=25 J=3 -> 32, m=5 w=25 -> 32, m=7 w=25 -> 34, m=5 w=26 -> 33 data wires at MAIN [E].
  Precision: w=25 leaves only ~0.25 tol for circuit-level approximation (FC's chain adds ~0.55 tol at w=26) -> w=25 needs a
  near-ideal chain; w=26 with m=5 leaves ~0.6 tol of room and is the safer candidate.
- 2026-11-24 calibration of FC per stage (raw emit inj0_ref, static Toffoli, generator tags) [M]: NORM 52 | ROOT 35 |
  CENTRE 9 | DIV1 124 | DIV2 122 | H1/HO 81 | MAIN 193 | END 123 | UNDO 777 (total 1516; post-chain 1493).
  FC base generator WITHOUT its fc2 patches (m=8, cap 64, `invsqrt_fc_g8.py full 20000`): 2152 Toffoli, 54 wires ->
  the 39q/1493 comes from heavy narrowing patches tuned to m=7; we cannot just set m=5 in FC.
- Register count of an in-place non-restoring MAIN with feed: live positions = rows_done + window + feed_left =
  w + 1 (constant while feed remains) + divisor m -> MAIN ~ w + m + 1 (+1 const/sign; FC m=7,w=26: 35 measured).
- HO cost model: in signed digits every monomial s_i s_j (s_l..) is affine in XORs of digit bits (FC's XOR-set terms), so
  HO = layered adds of weighted XOR bits; layers ~ max column height ~ (precision index)/2. Est. HO: m=7 ~5 layers (FC 81),
  m=6 ~130, m=5 ~180 Toffoli fwd [E]. Net m=5 vs FC: HO +100 fwd, MAIN/DIV windows 8 vs 10 -45 each, ROOT -15 -> ~0 net.
- 2026-11-24 MILESTONE-1 ANALYSIS (SPEC.md): own/model.py, model2.py (circuit-level DIVs, all x), hocount.py.
  Width law MAIN ~ w+m+1; HO monomials explode as m shrinks (m=7: 25-38, m=6: 60, m=5: 96-191 monomials);
  w=25 needs a chain 1.5x more exact than FC. Verdict [E]: 36q NO-GO in the FC family; 37q estimated A 1,665-1,750
  (> 1,646.69) plus the unsolved k>=8 marker. NEXT STEP: await coordinator/user decision (recommend parking invsqrt).
