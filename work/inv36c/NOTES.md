# inv36c: 36-qubit invsqrt from b08370f2 (37 q, official 60,769.42)

Goal: a 36-qubit invsqrt with cost < 60,769.42. At 36 q the limit is 60,769.42/36 = 1,688.04 Toffoli-eq/shot. The base
is at 60,769.42/37 = 1,642.42 (1,405.38 Toffoli + T/4 + 33 rotations priced by margin). So the budget is **+45.6
Toffoli-eq/shot** in total (the brief said about +37; either way it is a few dozen).
Python: /home/sajid/Work/google_quantum_ai/.venv/bin/python. Read ../inv75/NOTES.md first (anatomy of 75e43352).

## Files here
- `base.kmb` (sha b08370f2), `base.kmx` = text form. Its diff from ../inv75/base.kmx is only the b2190 T gadget
  (about 100 extra Clifford/T ops at kmx line ~28,295). Width structure is identical to 75e43352.
- `base_c.kmx` = canonical frame: the 66 unconditional depth-0 SWAPs relabelled away (`canon.py`), 36,719 ops plus
  a 21-SWAP final permutation. All op indices below are in this frame. All 4 HMR modes give x restored and clean.
- `sim75.py` (copy of ../inv75), `wmap.py` (busy mask after every op, 10,216 sampled x incl. 1..2048, modes
  zero/one/rand1/rand2 -> `wm_c.npz`), `prof36.py` (width per block), `ivl.py`, `runs36.py` (peak runs ->
  `runs.npy`, `runs_all.txt`), `touch.py LO HI` (per-wire writes/controls), `kdep.py` (does the data depend on k at
  fixed n?), `kdep2.py` (same, env LO for other k pairs), `subrank.py LO HI T..` (affine marker test on a k-subset), `affspan.py T..` (affine GF(2) dependency test), `sem36.py T..` (single-bit semantic match),
  `fires_rand.npy` (per-op fire probability, rand mode).

## Gate 0 results (2026-11-28): width map, all measured on the 10k-x sample
Width 37 at 12,286 op-times in 549 peak runs. Width 36 at 9,028 more.

| region (canonical ops) | what it is | runs | peak op-times | baseline at peaks | transients at peak | exp. Toffoli/shot |
|---|---|---|---|---|---|---|
| NORM 0-2,000 | x -> n = x*4^k in place, k bits split out | 3 | 63 | 27-35 | 2 / 10 | 133 |
| ROOT 2,000-4,600 | s0 = isqrt(n) bits + seed work | 0 | 0 | (max width 35) | - | 241 |
| FWD-DIV 4,600-6,960 | non-restoring divider: 8-bit divisor s0[2..9], Gidney ripple adds with a ping-pong carry pair (w9/w36), produces y30 = floor(2^30/sqrt n) bits 0..20 | 150 | 485 | 35 = 3 k + 32 data | 2 (old + new carry) | 236 |
| MID 6,960-8,300 | low Y digits / correction | 7 | 284 | 35 | 2 | 15 |
| ROUTER 8,300-9,120 | 33 rotations, k-shift muxes (k wires are USED here) | 19 | 284 | 35 | 2 | 101 |
| MBU-E 9,120-28,000 | reverse divider; deferred carry phases fixed by conditional carry-recompute chains | 323 | 10,535 | 34 (33 + w7) | 3 chain temps w14/w15/w27 | 249 |
| TAIL-F 28,000-36,719 | rest of uncompute (root, norm), deeper conditional chains | 47 | 623 | 26-31 | 6-11 | 431 |

Wire inventory (`sem36.py`, `touch.py`):
- **k wires: w13 = k0, w17 = k1, w28 = k2** (binary k, k in 0..10). They are busy from ~750 to ~36,700 but touched only in
  NORM (0-790), at 6,947-7,836 (k3 is briefly a separate wire, w14/w15) and in the ROUTER (8,300-9,115) and UNNORM
  (36,104-36,706). k3 (k >= 8) is absorbed in the data elsewhere. They are idle through every peak family except
  the router.
- **Root bits s0[2..9]** (s0 = isqrt(n), s0[10] = 1 implicit) are plain wires from ~2,500 to ~33,000. They are the
  divisor and Bennett garbage. At the phase, the Y word (y30 bits 0..18 exact plus ~7 low digits) already determines n.
- At the phase (8,300): 21 exact y30 bits + 7 low digits + s0[2..5] + k0..k3 + carries. This is the same shape as
  rithvik's chain in ../inv36b (Y word + root-bit garbage + k).
- MBU-E has a staircase of cold wires. ~12 data wires idle from 9,500 until their reverse row (w11 at 11,655 ...
  w7 at 23,623), then ~12 idle from their row until TAIL-F (w29 12,742-28,223 ... w11 24,710-28,538).

### Candidates costed
| candidate | finding | cost vs +45.6 budget |
|---|---|---|
| park/evict one k wire over 790-36,100 (covers FWD-DIV, MBU-E, most of TAIL-F) | **k is not a function of the data.** `kdep.py`: for x vs 4x (same n, k = 1 vs 0) all 36 non-k0 wires are bit-identical at every 500-op sample from 1,000 to 36,000 (except router 8,500-9,000). The body data is a function of n only. Parking needs a new joint (n,k) encoding that survives ROOT/DIV, i.e. a new generator (KB section 5.3: the same slack argument failed on the 46-q). Also wouldn't cover the 19 router runs | not available |
| affine marker slot for k2 (inv36b L2): an affine relation of the data that holds on every k >= 4 state (n = 0 mod 256), so k2 could be XORed in | `subrank.py 1024 16384`: deficiency 0 at all 13 times from 4,700 to 33,000 (zero + 2 rand modes). It appears only at 35,000 (UNNORM). `kdep2.py` repeats the x vs 4x test for k = 2/1, 5/4 (only k wires differ) and for x < 64 (data differs: that is how the existing k3 absorption works, via the low Y digits, where k >= 8 has 100x margin slack) | 0 hits |
| affine eviction of any wire | `affspan.py` at 17 times from 4,700 to 33,000: rank = busy+1 every time. 0 affinely dependent wires | 0 hits |
| in-place carry in FWD-DIV (Cuccaro MAJ instead of fresh carry) | the 3-wire argument from ../inv36b L1 holds here: after one Toffoli, a, sum and new carry can't all be held without the old carry. Needs +1 unconditional Toffoli per run | **>= +150** (150 runs, all executed every shot) |
| 2-temp fixup chains in MBU-E (erase c0 early, re-make it when c1 is MBU-erased) | +1 CCX that fires only when the chain runs and the HMR outcome is 1. Sum of P(opening op fires) over the 323 runs = 93.6 | about +47 (E alone) |
| same for TAIL-F | 47 runs, 6-11 temps, sum P(open) 43.6 | about +20-44 |
| evict a cold Y bit in MBU-E (e.g. w7 = y30[14], idle 9,493-23,623) | it IS a function of s0[2..9] + the other Y bits (sqrt n is known to +-4 from s0, so Y to +-4096, so bits >= 13 are fixed). Computing it needs floor(2^30/S) over an 8-bit S (256-entry lookup) plus a 14-bit subtract: about 300 Toffolis per erase/recompute | >> budget |
| drop a precision bit / divider digit | rotation margins LP-optimal on all x (../inv75); removing even the smallest rotation is infeasible | infeasible |

Sum of the cheapest local fixes: FWD-DIV >= 150 + MBU-E ~47 + TAIL-F ~20-44 + router/MID/NORM >= ~29 => **>= ~+250
Toffoli/shot against a +45.6 budget (about 5.5x over).** FWD-DIV alone is 3.3x over, and all of it is unconditional.

## Verdict: Gate 0 NO-GO (2026-11-28)
No transformation of b08370f2 reaches 36 qubits within budget. The reasons are structural and match the older bb676b95:
1. 37 = 3 idle k wires + 34 data/work. The data at fixed n does not depend on k (measured), so no k wire can be parked
   without a new joint (n,k) representation through ROOT and DIV.
2. The data is affinely tight at every sampled time. The known non-affine redundancy (high Y bits from root bits +
   low Y bits) costs a 256-entry lookup per use.
3. Peaks come in 5 stage families (549 runs). The forward divider's 150 ping-pong runs need +1 unconditional
   Toffoli each.
Nothing was built, no Kaggle kernel was run, the verifier was not run, and `best/` doesn't exist. The 37-q file is unchanged.

## NEXT STEP
None worth starting cheaply. A 36-q invsqrt needs a new generator in which one long-lived wire disappears over
4,600-36,000. Two directions, both multi-day with low odds:
(a) A divider/uncompute that keeps one fewer root-bit garbage wire. The Y word already determines n, so s0[2..5] are
    pure Bennett garbage at the phase. They are kept because the reverse divider uses them as the divisor.
(b) A joint (n, k) representation that frees one k wire. The data would have to carry n's trailing-zero slack
    through ROOT and DIV, i.e. ROOT and DIV would have to keep n's low bits raw.
Don't redo: k-wire parking with the current body, affine evictions, in-place carries in FWD-DIV, 2-temp MBU chains.
Each is costed above.

## CHECKPOINT
- No Kaggle kernels were pushed for inv36c. No candidate files. Local artefacts: base_c.kmx, wm_c.npz, runs.npy,
  runs_all.txt, ivlen.npy, fires_rand.npy (all regenerable in < 1 min with the scripts above).
