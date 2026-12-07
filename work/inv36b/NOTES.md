# inv36b: 36-qubit invsqrt, attempt 2 (base = v10 invsqrt bb676b95, 37 q)

Goal: 36 q at < 1,692.4 Toffoli-eq (budget about +45.7 over the 37-q base's 1,646.69), or any exact cost cut at 37 q.
Read first: ../inv36/NOTES.md (width map, failed levers), ../inv_fold/NOTES.md (T gadgets).
Python: /home/sajid/Work/google_quantum_ai/.venv/bin/python

## Files here
- `cur.kmx`   = v10 circuit as text (copy of ../inv_fold/v9.kmx; v9 and v10 invsqrt are the same sha bb676b95).
- `cur_c.kmx` = same with depth-0 unconditional SWAPs relabelled away (canon.py). 58,032 ops. Op indices below are
  0-based in this canonical frame unless stated.
- `sim.py`, `canon.py` = copies from ../inv36 (exact all-x bit-sliced checker; SWAP relabel).
- `ls2.py`  = small sampled-lane simulator (python ints, zero/one/rand outcomes), `LS(xs)`, `.vals(wires)`.
- `prof.py STEP x...` = prints wire occupancy and running Toffoli count every STEP ops for one x.

## Session 1 log (2026-11-22)
- [measured, static count along the zero-outcome path, x=1234567] Toffoli-like by stage (canonical op index):
  0-7,000 NORM+ROOT 380 | 7,000-10,200 divider 224 | 10,200-13,400 only 20 | 13,400-17,600 phase ~115 |
  17,600-27,000 257 | 27,000-29,000 0 | 29,000-54,000 ~500 | 54,000-58,032 ~50.  Total static 1,553.
  So NORM+ROOT and its reverse are roughly half of all Toffolis; rotations are 239 Toffoli-eq.
- Op histogram: CCX 1470, CCZ 41, CSWAP 42, HMR 1278, CX 29,974, CZ 11,881, Z_POW 55 (33 rotations + Cliffords/T).
- No generator source exists for this lineage (rithvik's dataset ships circuits only). ThemBones' generator
  (external/thembones_milestone-generators/invsqrt) is the 39-q lineage, a different chain.

## Tools added
- `sem.py` (lane sampling by k via env KS="0,1,.."; named integer candidates; GF2 span class), `semscan.py LO HI STEP`
  (which named bits lie in the wire span), `sem3.py` (deep root q = isqrt(n<<28) and y = floor(2^46/sqrt n) bits),
  `corr2.py T..` (best single-bit match of each wire, with disagreement rate), `stagew.py` (per-stage width/Toffoli
  table; writes `width_c.npy` = busy width after each canonical op, 12k lanes, zero/one/rand modes).

## Register / stage map (canonical op index; measured on sampled lanes, zero-outcome path unless stated)
The circuit is a chain of IN-PLACE approximate maps on the x register; this corrects ../inv36/NOTES.md, which read
ops 0-7,000 as NORM/ROOT only.
| stage | ops | static Tof | max width | ops at 37 | what happens |
|---|---|---|---|---|---|
| NORM | 0-750 | 46 | 37 | 59 | x -> n = x*4^k in place, k thermometer -> k0..k3 + kge4/8/9/10 |
| ROOT | 750-2,750 | 97 | 37 | 24 | n -> Q = isqrt(16n) (13 bits) + remainder, exact, in place |
| ROOT-EXT | 2,750-4,300 | 101 | 35 | 0 | remainder -> more root digits: S ~ 2^14*sqrt(n), 25-bit word, low bits approximate (wire/bit mismatch 0.1-9%) |
| PRE-DIV | 4,300-7,000 | 136 | 35 | 0 | low S bits consumed (unidentified product-type work); Q3..Q11 stay plain |
| DIVIDER | 7,000-10,250 | 229 | 37 | 810 | digits of Y ~ 2^46/sqrt(n) appear top-down (y31 at 8k, y23..y31 by 9k); divisor rows Q5..Q11; k leaves the span (absorbed) |
| CONVERT | 10,250-13,400 | 34 | 37 | 445 | Q8..Q11 converted into top Y bits (about 7 Tof); Y = y12..y34 on 21-23 wires (y22..y34 exact, y12..y21 mismatch 0.1-13%); k0..k3 restored |
| PHASE | 13,400-17,600 | 95 | 37 | 1,282 | 33 rotations on k-shifted Y |
| UNDIV-A | 17,600-27,000 | 256 | 37 | 2,646 | reverse divider with deferred fix-ups |
| GAP + UNDIV-B | 27,000-33,500 | 71 | 37 | 747 | |
| UN-PRE/EXT | 33,500-49,500 | 302 | 37 | 2,666 | reverse of PRE-DIV and ROOT-EXT (S word back at ~45k); 37 wide although the forward is 35 |
| UNROOT | 49,500-53,250 | 96 | 36 | 0 | |
| UNNORM | 53,250-58,032 | 90 | 37 | 743 | |
Wire inventory at the phase (k=0 lanes: 31 busy, plus k wires): Y word 21-23 wires, Q4..Q7 plain (4 wires, the
unconverted middle of S), about 4 unidentified garbage wires, k in 3-4 wires (+kge flags), 2-3 work wires.
Y alone determines n (dY/dn > 1 at this scale), so the 8 non-Y data wires are Bennett garbage of the approximate
in-place stages; they are held from creation to the mirrored point of the reverse pass.

## Step 2: levers costed (2026-11-23)
Width split (measured, `kcost.py`): on k=0 lanes alone the body never exceeds 34 wires (35 in the phase). The other
3 wires are k, held idle as plain wires through the whole body: k0, k1 and [k>=4] (`kw.py`; canonical w31/w30/w29,
relabelled around the phase). k>=8 (x<64) is marked inside the data. So 37 = 34 data/work + 3 k.
Peak runs (measured, `peakruns.py`): 357 runs at width 37; DIVIDER 153, UNDIV-A 92, UN-PRE/EXT 36, UNNORM 29,
PHASE 23, GAP+UNDIV-B 16, CONVERT 6, NORM 1, ROOT 1. 317 of them open with a CCX into a fresh wire.
Wire lifetimes (`life.py`): nearly every long wire is born by a CCX and dies by an HMR, i.e. the registers are
chains of AND outputs with deferred fix-ups, not plain integers.

| lever | result | status |
|---|---|---|
| L1 in-place carry (no fresh wire) in every peak step | 3 wires cannot hold a, sum and the new carry after one Toffoli (the two free wires must hold a^b and a^c, and neither a nor a^b^c is in their span). Needs >= +1 Toffoli per CCX-opened run: >= +317 static, about 7x the +45.7 budget | run count measured, cost per run argued |
| L2 park one k wire in the data (as k>=8 is) | needs an affine function of the data wires that is constant on every n = 0 mod 256. `hfind.py 256 1500`: deficiency 0 at 26 of 34 sampled body times (all of 7.5k-13.5k and 18k-28.5k). No marker slot exists | measured, zero-outcome path |
| L3 normalise by 16^j instead of 4^k (k in 2 wires) | n then spans 4 octaves, so the S and Y words need one more bit: net 0 wires | estimated, not built |
| L4 convert Q7 into Y like Q8..Q11 | would free a wire only over 10.7k-17.5k; divider and its reverse still need Q4..Q7 as divisor/garbage | estimated |
| L5 drop a precision bit | margin -62.6M (../inv36, measured there) | not re-run |

Verdict: no lever removes a wire over 7k-49.5k within +45.7 Toffoli-eq. Nothing was built; the official verifier was
not run; `best/` is empty. The 37-q file is unchanged.

## NEXT STEP
Nothing in progress. If this is resumed, the only untested direction is a new generator for the in-place chain
n -> S -> Y with one garbage wire fewer (8 now: Q4..Q7 plus about 4 unidentified). First job there: identify the
4 unidentified garbage wires at op 11,000 (k=0 lanes: w3, w7, w12, w18, w19, w25 are the unmatched ones in
`corr2.py 11000`) and what PRE-DIV (4,300-7,000) computes.
