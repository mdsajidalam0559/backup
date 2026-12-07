# inv75 — optimising maoxin123's 37-qubit invsqrt 75e43352 (official 60,774.106)

Base: `base.kmb` (= work/v22/stage/invsqrt.kmb, sha 75e43352…), `base.kmx` (text). Official base receipt:
work/v21/invsqrt.json (Q 37, mean Toffoli 1,405.377, T 3.0, 33 rot, eps 2.7835e-13, min_margin ≈ 53,936,460 units).

## Tools (this dir)
- `sim75.py`: numpy bit-sliced simulator on a chosen x set (lanes = x), per-op fire counts, exact phase in 2^-64
  turn units; `check()` = x restored / scratch clean / phase identical across HMR modes. 18k x in 0.4 s.
  Reproduces min_margin 53,936,460 and worst ratio 0.9989875177643798 (x=426) exactly.
- `rotlp.py`: rotation firing-bit extraction + cutting-plane LP on a sample (local, light).
- `fullrot.py`: Kaggle job: all-x extraction + exact LP + single-rotation removal tests (env NX for a small test).
- `mkjob.py SLUG MAIN FILES…`: builds a private Kaggle CPU script kernel in kg/SLUG with embedded files.
- `prof.py`: per-region Toffoli execution profile; `scan_andu.py`: AND-uncompute (MBU) candidate scan.

## Circuit anatomy (verified by simulation on a 18k-x sample)
- ops 0–9,117: forward compute, ~830 Toffolis always executed; rotations (33 + 1 exact T on q19 at op 8982)
  at ops 8,346–9,117 ("endpoint router": each rotation sits on a freshly computed AND in q19/q18/q25/q31,
  uncomputed by HMR).
- ops 9,117–28,000: measurement-based uncompute of the divider history: ~45 static Toffolis per 1,000 ops but only
  ~11 executed (conditional on HMR outcomes, p 0.06–0.25).
- ops 28,000–36,684: rest of the uncompute (~430 executed), conditional T gadget at 28,307–28,441 (4 T if b2190,
  b2190 = b1884 xor b361, p 0.5) => t_count = 1 + 4*0.5 = 3.0.
- No CCX AND-uncompute left to convert to MBU (scan_andu: 0 candidates).
- Rotation firing bits are deterministic in x (identical across HMR seeds).

## Results
- Sample LPs (66k x: x2.9, 262k x: x2.11) were misleading: the binding x were missing from the samples.
- **Full-x LP (Kaggle sajid0559/inv-rot-b, my sim, all 3,133,452 x): angles are ALREADY OPTIMAL** — LP 53,936,505
  vs current 53,936,452 units (+53 units, 0.0000 T). Full-x min margin 53,936,452 matches the official eps
  (=> 53,936,454). CLOSED. All octaves k=0..6 sit at the same min margin (LP-balanced); k>=7 (x<256) have 100x slack.
  Full-x B/phase saved: out/rot-b/src/rot_base.npz (packed B, phase). Full-x sim takes ~7 s on Kaggle.
- Implication scan (constant / equal / implied controls of every Toffoli, 4 HMR modes, 8k x): 0 candidates.
- Width: 37 wires simultaneously nonzero at 12,277 op-times spread over ops 0-35,000 (width-tight; 36 q = redesign).
- AND-in-span scan (`spanscan.py`, positive control passes): no Toffoli whose AND (CCX a&b, CCZ any pair,
  CSWAP c&(a^b)) lies in the GF(2) span of the wires + 1 => no Toffoli->Clifford rewrite. 0 hits.
- Single-gate deletion scan of all 2,035 Toffoli-like + T gates (Kaggle sajid0559/inv-del-a, 4k-x sample, 2 seeds):
  0 deletions keep x restored / scratch clean with an outcome-independent phase (674 leave seed-dependent phase,
  rest dirty). The T at op 8982 deleted: LP infeasible. `out/del-a/src/delscan.txt`.
- `pairdel.py`: no CCX whose target is next touched by an HMR (every AND is used). `scan_andu.py`: 0 MBU candidates.
- T gadget (ops 28,357-28,362) = phase i^maj(q18,q24,q22) conditioned on b2190 (p 0.5, 4 T => 2 T/shot).
  maj and the pairwise ANDs are NOT in the wire span at op 28,357 (`majspan.py`), so no Clifford rewrite;
  the CCX+S+MBU alternative costs 0.5 Toffoli/shot = same as 2 T. Closed.
- `rare.py`: 85 Toffoli-like ops act only on few x. ~25 unconditional ones in ops 7,370-9,097 act only on x<1024
  (most on x<256 / x<64, where the phase margin is 100x the global minimum): k>=6/7/8 arms of the router muxes.
- `armdel.py OP..`: deletes such an op and auto-repairs the MBU fixups (after each HMR whose measured value changed,
  insert Z/CZ/parity-product Clifford phases conditioned on that HMR bit). Repair works (x restored, clean,
  outcome-independent phase) for 8442/8474/8502/8634/8689/8721/8921, but every one feeds a large-weight rotation:
  phase error 1e11..1e16 units at the affected small x (tol there ~1.4e11..1e12) => infeasible. Others are chains
  the simple repair cannot express (unrepairable) — their rotations are also large-weight. Closed for single arms.

- **Rotation removal / T<->rotation swap (Kaggle inv-tswap-a, all x, 165 LPs): all infeasible.** For every rotation
  j: (A) free the exact T at op 8982 as a rotation and pin j to a Clifford angle; (B) free the T, pin j to a T angle;
  (C) keep the T, pin j to a multiple of 1/4 (= remove it). Closest: removing q31@8780 (weight ~2.4e8 units) or
  q25@9037 (~5.1e8) leaves LP optimum -5.4e7 units, i.e. the arithmetic would need ~1.1e8 units (17% of tol at
  k=0) less error on every octave k=0..6 before one rotation (~7.2 Toffoli-eq) could go; costed as worse than the
  saving (an extra divider row or correction term is 25+ Toffolis). Log: out/tswap-a/tswap.txt.
- **Delete + MBU auto-repair on the 674 seed-dependent deletions (Kaggle inv-arm-a):** 23 repair to a clean,
  outcome-independent circuit, all with phase errors 3.9e9..3e14 units (best: CCX op 8783 feeding q19@8787,
  -3.9e9); 592 stay outcome-dependent, 55 unrepairable, 4 errors. 0 feasible. out/arm-a/src/armscan.txt.

## Verdict (2026-11-27)
No verified improvement on 75e43352. Every cheap lever is closed: angles LP-optimal on all x, no rotation removable,
no local Toffoli/T rewrite (deletion, implication, AND-in-span, MBU, arm-delete+repair), T gadget at its minimum,
width-tight at 37. best/ is empty; the official verifier was not run on any candidate (none qualified).

## Kaggle kernels (private, sajid0559, no inputs; files embedded by mkjob.py)
- inv-rot-a: full LP + single-rotation removal (done after 6,969 s): same LP result (+53 units), all 66 removal
  tests infeasible — agrees with inv-tswap-a. out/rot-a/rot.txt.
- inv-rot-b: full LP only -> angles optimal (done). Output out/rot-b/.
- inv-del-a: single-gate deletion scan (done, 0 hits). Output out/del-a/.
- inv-tswap-a: T<->rotation swap / rotation removal LPs on all x (done, all infeasible). out/tswap-a/.
- inv-arm-a: delete + auto-repair MBU fixups for the 674 "seed-dependent" deletions (done, 0 feasible). out/arm-a/.

## NEXT STEP
Nothing in progress. Only design-level routes remain, each multi-session and uncertain:
1. Router coarse shift: 6 CSWAP + 12 CX-CCX swaps (ops 8,379-8,408) and their exact undo (9,141-9,170) cost 36
   Toffolis/shot; folding that select level into the per-rotation muxes looked cost-neutral on paper (estimated).
2. Precision-for-rotation trade: ~1.1e8 units less arithmetic error on all octaves would let one rotation go
   (-7.2 Toffoli-eq); needs an error budget per stage (not mapped yet).
3. 36 qubits (+2.7%): needs a new generator (width-tight at 12,277 op-times across ops 0-35,000).
If a new public invsqrt appears, re-run the same pipeline on it: rotlp.py sample check, then mkjob.py with
fullrot.py (LP), tswap.py, delscan.py, armscan.py (each takes minutes on a Kaggle CPU).
