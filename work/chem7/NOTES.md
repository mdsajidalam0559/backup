# chem7: cheaper 7-bit DF-THC shape than ThemBones (9,127,46) — working notes

Sandbox for the chemistry 7-bit shape study. Tools adapted from ThemBones' milestone generators (Apache-2.0,
credit ThemBones; see `LICENSE`, `NOTICE` copied here). `tbtools/` = their `chem/tools/` with one local patch class:
`DATA = os.environ.get("QCC_DATA", ...)` (marked `chem7: env override`) and `chem_c4_build.py` C4_DEAD_BATCHES=none
(marked `chem7`). Run everything with `QCC_DATA=/home/sajid/Work/google_quantum_ai/data`.

## Layout
- `tbtools/`, `tbtable/` — copies of ThemBones `chem/tools`, `chem/table`.
- `scripts/cost_sweep.py` — official `heuristic_costs` + two loader models (linear per row; block model).
- `scripts/check_loader.py` — drop-in check of replacement loaders (official `recover_words_from_circuits` +
  `evaluate_words` against the submitted family in `work/tb_bundle/final/dfthcsos`). Run with `bin/kmpy`.
- `fit/` — continuous fits (`tbtools/chem_factor_fit.py`, jax-cpu float64, 4 threads ≈ 0.25 s/iter at 1143 vectors).
- `port/` — loader search drivers (`port/sh/r86k.sh` = port4's `r86()` with paths rewired).
- `round/` — rounding (frelgcjl) inputs.

## Findings (2026-11-21)
See the log below; the report to the coordinator summarizes.

## Log
### 2026-11-21 (agent session 1)
**What ThemBones' pipeline really is (from logs/scripts):**
- FS (fit) produced continuous parents for C=46 (`g2c` = 148.45 mHa², i.e. **12.18 mHa continuous**). Fit dumps not shipped.
- The **race** = 7-bit ROUNDING (`chem_t10_frelgcjl.py`, JAX/GPU) of a parent under a relation LAYOUT
  (`rel/t10s4/G10P57x_r1.txt` = our `tbtable/rel.txt`) with a tree order (= `all_c.npz` tree_edges);
  tickets in `tools/sh/chem_t11_races.txt`, recipe in `tools/sh/chem_t10_s5tick.sh` (fine4 schedule = 240 stages,
  LM windows, `--max-minutes 900`, cards with 4 GPUs each, ~7 natural draws per parent). Output `rounded.npz`,
  rounding's own error_2 **19.930 mHa** (+249 mHa² over the parent).
- The **table step** (`sh/chem_t10_pfin.sh`: `chem_t10_obcar.py` → obsigned → vtab → `r48_chem_q7c_refit.py` →
  `chem_ld2_e11car7.py` → pcheck/prepair) is CPU-only (JAX_PLATFORMS=cpu), ~1.6 h per attempt on 12 workers; it only
  rounds the 76 one-body rows and refits W/H2_I. The two-body words are fixed by then.
- `chem_c3_entry_raw.py`, `lead_gauge.py`, `chem_rk7_table7c.py`, `chem_wr7_table7c.py`, `chem_t1x_race.sh` are
  **not in the release** (manifest checked). Equivalents: `r63_chem_wired_entry.py` (assembly), our `work/tbchem` gauge/refit.
- Verifier uses only the circuits' recovered words (submission angle_words are not compared): dead words are free.

**Cost sweep (scripts/cost_sweep.py):** heuristic Toffoli has a cliff at B ≤ 110 (−420 T). (9,110,46) = same R, C as
ThemBones: −5.6% (block loader model) to −9.8% (linear). (10,108,42): −3.9% / −5.7%. (10,110,42) −3.7% / −4.8%.

**Fit (CPU, jax float64, 4 thr, 0.25 s/iter):**
- ThemBones all_c relaxed continuously: 19.999 → 13.20 mHa in 5,000 L-BFGS iters (20 min), still falling ~0.05/250.
  Their parent was 12.18: our quick relax does not reach it.
- Progressive prune 127→110 (dropb:2 + 600 iters per step): 125: 15.66, 123: 17.59, 121: 19.60, 119: 21.24, 117: 21.90,
  115: 25.51 (under-converged; machine rebooted at this point). Removal impacts 330–1600 mHa² per vector: no slack vectors.

**Loaders (unchanged table):** dead-cell toggles are coupled along the batch chain (a toggle of batch k moves
delta_{k+1}); chain-dead cells (dead in batches k..14) exist only in batches 13 (6) and 14 (285).
k2 (theirs 223, the port's b1 fallback) rebuilt with NO toggles: 2-core run 224; 8-scan run (48 pairs) **223 = theirs**,
census found no deliverable pair for the 221 form. `scripts/check_loader.py` validates drop-ins (PASS on their k2).
- Machine rebooted mid-run (uptime reset ~02:12 local). Killed: prune110 (at 9x115), rounding smoke, nothing else.
- Rounding smoke on CPU (relaxed 9x127 parent, race recipe): setup OK (63 relations, 70 columns, fp placer), sdyn table
  154 s, conditional table 943 s on 1 core, first stage started. Engine is shape-generic (no 77/1219 constants
  outside self-tests). GPU stage timing must come from the Kaggle run.
- add_group (scripts/add_group.py): (9,127,46) → (10,127,46) with a 10th group on the 127 strongest vectors, exact
  weight sweeps: 13.20 → 13.01 mHa only.
- Convergence check (3 threads): conv115 (9,115,46) 25.51 → 22.51 after 1000 iters; conv127 13.20 → 13.16 after 750.
- k2 re-search reproduced their count independently: our p23 b1 = 223 Toffolis (different circuit bytes),
  `check_loader.py` PASS (words identical, metrics identical).

### Stage-2 verdict (2026-11-21)
- Fit: NO-GO as a warm start. ThemBones' table has no redundant vectors (removal impacts 330–1600 mHa² each, i.e.
  more than the whole error² budget). Pruning 127→115 per group already costs ~9 mHa at equal effort.
  Needed: a parent ≤ 12.2 mHa at the new shape. Even the unchanged shape only relaxes to 13.2 here in 20 min.
  The GPU fit notebook (`kaggle/chem7_fit/`, ~2–4 T4-h) is the only cheap test left; low odds.
- Rounding: runnable, but the expensive step. The race recipe's LM windows have time caps (84 stages × 300 s +
  124 stages × 600 s) that a T4 will hit. Estimate 15–25 T4-h per draw (2 sessions with resume); ThemBones ran
  ~7 draws per parent on 4-GPU boxes. With 25 GPU-h/week: about 1 draw a week.
- Table step: CPU, ~1.6 h per attempt at 12 workers → ~3–4 h per attempt here (6 threads); 1–2 attempts.
- Loader port for a new shape: CHEM_HB is parameterized (they ran 1210-row tables), but HB = 67–74 is untested
  (e.g. C4_DEAD_ROW=3:2:72 names block 72). ~60 core-h at their scale → 10–12 h locally, plus debugging.
- conv115 at 1500 iters: 21.75 mHa (falling ~0.35/250); conv127 at 1250: 13.12. Both runs left to finish 4000 iters
  (`fit/conv115.out`, `fit/conv127.out`).
- Kaggle folders, ready but NOT pushed:
  - `kaggle/chem7_fit/` (GPU prune test, dataset `dataset/` 7.5 MB). This is the cheap decisive test.
  - `kaggle/chem7_round/` (race recipe, resumable). Parked: `dataset/parents/` is empty until a parent of
    ≤ 12.2 mHa exists.

## Loader wins on public families (2026-11-21/22)
Tool root `qroot/` = ThemBones' tools with every shell script path-rewired; `qroot/py310` = /usr/bin/python3.10 with
the user site (numba), `-I` dropped. `scripts/assemble.py` (family + replaced loaders → folder, refuses any live-word
or metric change), `scripts/check_loader.py` (BASE env selects the base family).

**Almond Labs base (3,465/pass), dropped on redirect:**
- k14, R89 23-output form (target 216, own toggles free): dead supply 61 cells per group-4 output, the census never
  finds 6 consistent relations (6 pairs × 13 kill columns). No 216.
- k8, same form: 71 cells per output, 0/6 everywhere. No 216.
- k2, R86 form (target 221): with batch-1 dead words, all 48 pairs have deficit 1. With batches 1+2, 5 pairs are
  deliverable (84/14/3/3/3 layouts), but every layout built gives 223 (p47 ×3, p28 ×2); p17/p6/p4 give no loader.
- k1 plain S5T rebuild test: stage A 149 → S5 route 253 before the stop (S5T not reached).

**pub33102 base (3,395/pass; rithvikredrouthu + rupam2020 + boristown's k6 chain, ozertuu's table):**
per k 247 242 220 219 220 242 221 242 214 219 220 242 219 214 214. Every count is already below the best our
ThemBones-derived tools reach: 24-output forms 221 (R86), 23-output 216 (R89), kept loaders 250 (S5T+), k0 263.
**No candidate win is open with our toolchain.** The only visible slack is k6: rupam2020's k6 (220, hash dd666ec0)
was left out of the chain by the public DP (incompatible dead-word error states with rithvik's k5 / k7 at 242). That
family is not on disk here (no network), so it cannot be tested.

**k6 −1 chain search (2026-11-22, `chain/families.py`, `chain/dp.py`):**
- Families recovered with the official `recover_words_from_circuits`:
  pub33 3,395 · rupam 3,445 · rith_d = rith_f 3,414 (identical loaders) · almond 3,465 · tb 3,468.
  All agree with the target table (pub33 npz, ozertuu fc4b4c01) on every live word.
- DP over dead-word error states (loader = register ^= D(address)), with 2–4 distinct variants per k: optimum
  **3,395 = pub33 itself**. Runner-ups are 3,401 (almond k12 + rith_d k13/k14) and 3,402.
- Rupam's k6 (220) cannot chain:
  - It was built against rupam's batch-5 dead values at 29 cells (24 rows) that are LIVE in batch 6.
  - Pub33's k5 (242, rithvik's compiler) loads other values there.
  - After rupam's k6, pub33's k7 meets 55 live conflicts in batch 7.
  - Fixing either side needs a new k5 and k7 at 242, beyond our tools (S5T ≥ 250).
  - Address-decoding fix-ups would cost far more than 1 Toffoli.
- Result: no chain below 3,395. Nothing written to `pub33_plus/`.
