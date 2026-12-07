# Handoff: Kaggle "Google Quantum AI – Verifiable Quantum Circuit Compilation"

Status as of **2026-11-21, evening IST**. This is a self-contained summary for an independent agent picking up the work:
what the competition is, where the frontier stands, what we tried, what worked (with numbers), what failed (with
numbers), what tools exist, and what is still open. Measured numbers come from the official verifiers unless marked as
estimates. File paths are relative to the project root.

---

## 1. The competition

- **Task:** submit three quantum circuits in Google's `kickmix` format. Each is classically verifiable:
  1. **invsqrt.** Apply the phase e^{2πi/√x} to a 22-bit input x ∈ [1, 3,133,452].
     Cost = Q × (mean executed Toffolis per shot + T/4 + rotation T-cost/4).
  2. **DQI.** A reversible Reed–Solomon syndrome decoder over GF(2¹²): [4095, 4025, 71], 70 syndromes, 840 qubits, up
     to 35 errors. It applies the phase (−1)^{mask·e} and restores everything.
     Cost = R(failures) × Q² × T, where R is a Clopper–Pearson factor at 2⁻¹²⁸ over 102,400 shots.
  3. **Chemistry (dfthcsos).** Block-encoding of the FeMoCo Hamiltonian (N = 76 orbitals) via a DF-THC factorization,
     with angle-loader circuits. Cost = λ_eff × T_total × Q_total. The limits are error_1 and error_2 ≤ 20 mHa and
     E_gap > 3.914898; the angle circuits are capped at 128 qubits.
- **Score** = geometric mean over the three tasks of (reference cost / cost).
- **Draws:** verification is seeded by the SHA-256 of the circuit file plus a salt. The leaderboard uses secret salts,
  and the final private leaderboard uses a different one. Only DQI (failures) and the measurement-dependent Toffoli
  means vary with the draw.
- **Dates (23:59 UTC):**
  - milestone prize: 2026-11-20 (passed);
  - longest-leader cutoff: **2027-01-04**, when leaders' notebooks must be public;
  - team merger deadline: 2027-01-13;
  - **final: 2027-01-20.**
- **Limits:** 5 submissions/day, 2 final picks, teams of up to 5. Winners must release code under Apache-2.0.
- **Submission format:** a zip that **must be named exactly `submission.zip`**, containing `invsqrt.kmb`, `dqi.kmb`,
  `dfthcsos/angle_k_0..14.kmb` and `dfthcsos/submission.npz`. **Only one submission can be pending at a time.**
  The leaderboard shows the team's best submission.
- **Rejections the local verifiers don't catch:**
  - qubit or bit id ≥ 699,050;
  - duplicate files in the zip;
  - `angle_k` numbering with gaps;
  - non-little-endian or non-float npz arrays (`tree_edges` must be an int type);
  - `.kmx` text files (Kaggle needs binary `.kmb`).

## 2. Where we stand

- **Our submissions:**

  | Version | Score | Rank | Contents |
  |---|---|---|---|
  | v1 | 31.68005 | 34 | ThemBones set + our chemistry refit |
  | v2 | 31.68986 | 15 | v1 + our invsqrt cut |
  | **v3** | **31.70034** | **14** at the time, inside gold | Almond Labs set + our invsqrt cut stacked on it |

- **Then the frontier jumped (2026-11-21 morning).** The top teams published after the milestone. The best public set
  now scores **33.1019** (boristown) / 33.10186 (goodpjw2008), and about 250 teams copied it.
  - Plateau: 33.10018 (136 teams) / 33.1002 (112 teams).
  - Gold line at last check: **33.10534** (rank 17 of ~3,500). #1: 33.348 (not public).
  - **v3 is now around rank 436.**
- **Best public components** (all Apache-2.0; downloaded to `external/pub33102/unz/`):

  | Task | File | Author | Qubits | Cost |
  |---|---|---|---|---|
  | invsqrt | `d2148a7c` | rithvikredrouthu ("Shut up and Calculate") | **37** | 60,955.33 (1,553 Toffoli-like, 13 T-like, 33 rotations) |
  | DQI | `4b572141` | tonylica ("Quantum AI 32.85306 Ready") | **900** | 3.050416e11, 0 failures |
  | chemistry | loader chain (rithvikredrouthu + rupam2020 + boristown's k6) + table `fc4b4c01` (ozertuu) | — | 405 | 252,534,924.82 (13,290 Toffolis/shot, 3,395/pass, λ_eff 46.918211) |

## 3. What worked: our three verified gains

All three were accepted by the official verifiers on two salts and scored exactly as predicted on the leaderboard.

1. **Chemistry weight refit at fixed angle words** (on ThemBones' (9,127,46) 7-bit table):
   - λ_eff 46.932071 → 46.928463; cost 255,384,620.97 → 255,364,983.46 (−7.7e-5).
   - Method: an augmented Lagrangian with L-BFGS-B over (w, H2_I), splitting |·| variables into ± parts, then a
     Gauss–Newton projection onto the three active gates (error_1, error_2, E_gap), with a 3e-9 Ha safety margin.
   - Only W and H2_I change; the loaders stay byte-identical.
   - Code: `work/tbchem/` (`model.py` is a torch float64 model matching the official metrics to ~1e-16).
2. **invsqrt exact cut** (on ThemBones' 39-qubit circuit; −1 Toffoli, −2 T):
   - A controlled-S gadget at ops 9440–9451 (CCX into a temp, T/T†, HMR + conditional CZ) was rebuilt as early
     Clifford phases on indicators [x<16] and [x∈{2,3}] that the circuit already held, plus a −1/4 half-turn shift of
     one rotation. The phase is bit-identical.
   - Cost 63,055.04 → 62,996.54.
   - Code: `work/tb_invsqrt/` (`edit1.py`, `sim.py` = an exact all-x checker over 5 measurement modes).
3. **Stacking our invsqrt cut onto Almond Labs' improved set:**
   - The two edits were independent (theirs, "LEND29", was at op ~17512).
   - The all-x check passed; the official cost was 62,977.03; the score was 31.70034.
   - Code: `work/stack/edit_almond.py`.

**What made these work:** fast stacking on each new public release, exact all-input checking, the official verifier
on two salts before every submission, and keeping DQI byte-identical to a ticket known to be clean on the leaderboard
salt.

## 4. What failed, with numbers (don't repeat these)

### Chemistry
- **λ_eff floor:**
  - Proven: λ_eff ≥ √(3.914898 × 559.132) = 46.787 for any submission.
  - Optimizing the W offsets alone converges back to the public W.
  - The refit on the newest public table (λ 46.918211) gives **no gain** within a 3e-9 Ha margin: the best feasible
    point is 46.918218. The table sits closer to the limits than that.
- **The 8-bit era (8,143,44):**
  - Cheaper shapes from scratch stall at 30–47 mHa.
  - Merge-then-prune from the public table reaches (8,129,44) at 17.1 mHa continuous.
  - **But 8-bit coded rounding loses about 110 mHa** (continuous 14.15 → coded 127). The public table is a strict
    discrete local minimum, so the trim route is dead.
  - The Givens sign gauges are fully used up by the codes (each vector has a unique representation).
- **7-bit regime (the ThemBones / current frontier lineage):**
  - The real pipeline is a continuous fit parent (~12.2 mHa), then a **GPU rounding race** (~7 attempts per parent,
    each up to 15 h on multi-GPU machines), adding about +249 mHa² (→ 19.93 mHa).
  - A cheaper shape needs a continuous parent ≤ ~12.2 mHa:
    - ThemBones (9,127,46) polished on GPU: 12.084;
    - (10,108,42) via a 10th zero group + OBS pruning: **16.29**, a no-go;
    - (9,115,46): 20.9.
  - Every vector counts: removing one costs 330–1,600 mHa².
  - Cost-model caution: loader cost tracks 16-row blocks, not rows.
- **Loaders:**
  - An exact shortest-path search over all six public loader families reproduces the public optimum (3,395/pass).
  - rupam2020's 220-Toffoli k6 clashes with its neighbours at live cells.
  - ThemBones' own tools can't reach the public counts (k0 247 vs 263; 242 vs 250; 219–221 vs 221; 214 vs 216).
  - Beating them needs a better loader compiler.
- **Earlier dead ends:** brot 7 on the 8-bit shape (142 mHa), vector truncation (341), group compression (663),
  B ≤ 128 at brot 8 (Q ≈ 700).
  - Note: **B ≤ 128 is fine at brot 7**. We wrongly closed that region at first, so sweep (R, B, C, brot) jointly with
    the official `heuristic_costs`.

### invsqrt
- **Rotation-angle LP** (exact; the verifier's ε = π·min_margin/2⁶⁴/n_rot): **already optimal** on ThemBones' 39 q
  (51,917,278) and rithvik's 37 q (36,584,657). Tools: `work/tb_rot/extract.py`, `lp.py`, `work/rot37/lp37.py`.
- **Exact edit searches:** quadratic-span moved phases, single-gate deletions, measure-first, dead writes, LEND/lent
  wires, CCZ/CSWAP and relays.
  - On the 39-q circuit: only our one cut (and Almond Labs' LEND29) exist.
  - On the 37-q circuit: **nothing**. None of its 13 T gadgets is rewritable (the needed indicators are never held);
    the conditional CS gadgets are already cheaper than a Toffoli.
- **Flag packing** (older 46-q circuit): infeasible, since no bitwise slack survives the square-root stage.
- **36-qubit push (2 sessions):**
  - The 37th wire is needed by ~35 long-lived wires across ops 7k–57k.
  - None of 4 levers works: one fewer digit gives margin −62.6M; recomputing s9 needs all 22 quotient bits; the k≥8
    wire covers ≤ 10% of peaks; recomputing the remainder is too expensive.
  - **Needs a from-scratch narrower generator.** Notes: `work/inv36/NOTES.md`.

### DQI
- **ThemBones' 901 q:**
  - One exact saving, E1 (−5 Toffolis/shot): a fix-up block replaced by a Z on a wire holding the same value. File
    `work/tb_dqi/data/e1_l6.kmb`; not submitted.
  - The five other candidate blocks are false or unprovable.
  - The Chien/Forney loop and the GF(64) fix-ups are already tight.
- **tonylica's 900 q (current):** **nothing**.
  - An exact ANF value-numbering pass finds only never-executed gates.
  - No E1-type rewrites.
  - Product holding is impossible: full 900-wire width occurs inside every candidate span.
- **Textbook decoder algorithms** (BM, Euclid, FFT/modular) need 5k–10k field multiplications vs the circuit's ~1.6k:
  no rewrite.
- **Risk:** one DQI failure costs ~0.15% overall. Changing the DQI file re-draws the shots. The leaderboard keeps the
  best score, so a bad draw only wastes a slot publicly, but for the final private ranking every file is re-drawn
  anyway.

## 5. Tools and assets on disk

**Verification**
- Official verifiers: `data/verifiers/{invsqrt,dqi,dfthcsos}/`. Python 3.13 with the competition `kickmix.so`:
  `bin/kmpy` / `bin/py313`.
  - invsqrt: `invsqrt/verify_submission_invsqrt.py FILE --max-workers 4 [--salt alt-salt-1]` (~7 min);
  - chemistry: `dfthcsos/verify.py DIR` (~30 s);
  - DQI needs > 9 GB RAM (OOMs locally in `reaction_depth()`). A Kaggle CPU notebook is prepared at
    `kaggle/dqi_verify/`; it bundles a Python 3.13 runtime.

**invsqrt**
- `work/inv37/sim.py` (37 q) and `work/tb_invsqrt/sim.py` (39 q): exact all-x checkers.
- Search scripts in `work/inv37/`, `work/stack/lend/` and `work/inv36/` (`widthmap.py`, `lpdrop.py`, `budget.py`, …).
- Rotation LP: `work/tb_rot/`, `work/rot37/`.

**Chemistry**
- `work/tbchem*/`: refit (model, opt, write_sub).
- `work/chem7/`: ThemBones' tools rewired (`qroot/`), `scripts/check_loader.py`, `scripts/assemble.py`,
  `chain/dp.py` (loader chain search).
- `work/optlab_grow/grow_prune.py`: GPU/CPU continuous fitting with OBS pruning and fp32/fp64.
- `work/loaderlab_10bit/`: 8-bit-era loader compiler, any row count.

**DQI**
- `work/tb_dqi/sim/`: bit-sliced kmb simulator, value numbering, exact ANF passes.
- `work/tb_bundle/make_ticket.py`: rebuilds ThemBones-style reroll tickets byte-exact.

**Public sets downloaded** (all Apache-2.0): `external/pub33102/`, `external/almondlabs_31690/`,
`external/thembones_milestone-*`, `external/ds_rupam2020_*`, `external/ds_rithvikredrouthu_*`.

**Compute:** Kaggle GPU (T4×2), 30 h/week per account, 2 accounts in the team. Local machine: 12 cores, 15 GB RAM
(~7 GB used by other apps). fp32 on a T4 is ~4.4× faster than fp64 for the fits.

**Full history:** `KNOWLEDGE_BASE.md` (§0 status and the dated log entries).

## 6. Open leads and recommendations

1. **Highest value, low odds: a 36-qubit invsqrt** (+0.9% overall). It needs a from-scratch generator for the divider,
   phase and table stages, one wire narrower. Break-even A < 1,693 Toffoli-eq (base A ≈ 1,647.8). Start by
   reverse-engineering rithvik's divider recurrence into an exact integer model.
2. **DQI design-level:** about 1,064 executed Toffolis/shot pay for measurement fix-ups, most of it in four blocks
   (q837 at op 60140097: 406/shot; q26: 208; q328: 208; q78: 206). A cheaper payment scheme for those blocks is the
   only DQI lever left.
3. **A better chemistry loader compiler** (rithvik's or rupam's methods), to beat 3,395/pass. Each Toffoli per pass is
   worth ~+0.0016.
4. **Release watching:** the next big public wave is expected around **2027-01-04** (longest-leader notebooks). The
   proven pattern is: download within hours, re-run the exact searches, the rotation LP and the chemistry refit on the
   new circuits, stack any independent gains, verify on two salts, and submit.
5. **Final picks (2):** the best verified stack, plus one safety variant. For the private ranking, exact DQI savings
   are risk-neutral, because every file is re-drawn.

## 7. Rules we followed (keep them)

- Use only clearly licensed (Apache-2.0 / CC0) public components, with credits. Note: rupam2020's Kaggle metadata
  says "Unknown", but the dataset ships an Apache-2.0 LICENSE file.
- Exactness first: an all-input check (identical phase, x restored, clean wires, all measurement modes), then the
  official verifier on two salts, before any submission.
- Never trust a modified verifier. Keep DQI byte-identical to a known-clean ticket for public submissions.
- Private compute notebooks and datasets only. Submissions need the team owner's explicit approval each time.
