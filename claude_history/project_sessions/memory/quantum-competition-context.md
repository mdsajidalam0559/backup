---
name: quantum-competition-context
description: "Kaggle \"google-verifiable-quantum-circuit-compilation\": goals, deadlines, scoring, current strategy and local setup quirks"
metadata:
  node_type: memory
  type: project
  originSessionId: 34294d58-0a55-4c10-a2d8-6a86e66aa0bd
  modified: 2026-11-14T20:05:19.006Z
---

User (Kaggle `sajid0559`) is competing in Kaggle `google-verifiable-quantum-circuit-compilation` (Featured, $150k).
- Competition files are in `data/` (downloaded 2026-11-13 via kagglehub).
- Project venv `.venv/` (uv, Python 3.12) has kagglehub, the kaggle CLI, PyPI kickmix, numpy/scipy and torch-cpu.
- **Read `KNOWLEDGE_BASE.md` (repo root) first.** §0 is the resume-here status; it also holds all findings, dead
  ends with numbers, tools, assets, rules and the experiment log. Keep §0 and §9 updated after every experiment.
  `NOTES.md` is only a pointer.

Deadlines (11:59 PM UTC): mid-competition milestone prize 2026-11-20 (needs a public notebook); longest-leader cutoff 2027-01-04; entry/team merger 2027-01-13; final submission 2027-01-20. 5 submissions/day, 2 final picks, team max 5. Winners must open-source under Apache 2.0.

LB score = geometric mean over 3 tasks of (ref_cost / cost). The public frontier was 27.11 on 2026-11-13 and 27.30 on 2026-11-14. The top was 29.91 (several teams at 29.4-29.8).

**Standing priority (user, 2026-11-15): top-20 first, else secure at least silver.** As of 2026-11-17 the user chose to wait for the 20 Nov milestone notebooks before the next push; read KNOWLEDGE_BASE.md §0 first.
- P1 is the chemistry push: a cheaper shape like (6,143,64) matched the public shape at equal training. Go/no-go
  ~2026-11-18; if go, a working chemistry submission by early December.
- P2 runs in parallel: weekly public-frontier checks, small verified gains (the invsqrt search loop), and
  Apache-2.0-only components with credits.
- Endgame: hold gains until the last days, stack them on the latest frontier, and pick 2 final submissions.
- Kaggle GPU quota is 30 h/week, with at most 2 concurrent GPU sessions.

**Status 2026-12-07 (latest):** v44 33.62521 rank 327/4348 bronze (ref 59473121; v43 + DQI CNOT-swap 0af13d33, public-LB hold). Prev: v43 33.62518 rank 167/4301, silver (ref 59437996; v42 + maoxin angle_k_11 f4c95d1e, T 12,870, npz be3726ef kept; chem 244,258,684.80). Two systemd user watchers: qcc-watch (releases) and qcc-lb (leaderboard rank/medal/new-level alerts); both die on reboot, restart both. User wants the LB watched closely ("we should not miss it").
**Status 2026-12-04:** v42 33.62344 rank 121 (ref 59334304; v41 + refit npz be3726ef). Earlier v41 33.62335 rank 118 (ref 59295643; goodpjw r86 one-norm-kink set + our refit npz c0297dbd; 9th in a 99-team tie, on the silver line). Before: v40 33.40544 (ref 59240919; goodpjw invsqrt 4c903fac + loaders 3-5 + our refit npz 818e5806) fell to rank 522 after the 12-02 evening jump to 33.62335 (goodpjw "Past the One-Norm Kink"); gold 33.75938. Watcher dies on every reboot (12-02 16:26, 12-03 10:26): restart it first. **Earlier, 2026-12-01:** v39 best, 33.40293, rank 56 (Elias 36-qubit invsqrt c04bf1d0 60,159.25 + DQI 3fb3bafb + goodpjw loaders 1-5 + our refit npz c317f2b1). Gold line 33.479. Before that v33 33.31435. v32 was 33.31434 (maoxin invsqrt fb9f8e5a + konrad DQI 6f292c66 + our refit of Atakan V3 npz); watcher died with a reboot 11-29 (check it first after restarts); 11-28 research (36-q invsqrt, DQI HK/reverse) all NO-GO (public copies flood ties within hours; gold ~top 17 needs ~33.40+). Verified builds now auto-submit (standing OK, see [[no-push-without-asking]]). Running 11-28: 36-qubit invsqrt agent (work/inv36c) + DQI scoping agent (work/dqi_scope). Strategy that works:
stack each public release within hours + our careful weight refit (wins tie order). Own-research tracks tried 11-27 and CLOSED
with evidence: invsqrt 75e4 local cuts, loader -1 (needs window builder), live-word descent (needs full loader re-solver),
cheaper chemistry shape (fit stalls 22 mHa vs 12.2). Teammate GPU only via work/tools/team_kaggle.sh. See work/RESUME.md.

**Status 2026-11-14:**
- No improvement of our own yet. Every quick lever was measured and closed (see NOTES.md).
- Two independent advisor agents agree all three public circuits are near their design floors.
- The user chose a middle path: long background searches (GF(2^24) multiplier rank via tools/flipgraph), daily forum and LB checks, and submitting only once we have our own gain on top of the latest public frontier.
- The public bundle is not submitted. User decision (2026-11-15): no test submissions; submit only once we have a real verified gain of our own.
- 2026-11-21: team "ferm1ons" = sajid0559 + **afshanperween** (verified on the leaderboard). This replaces the earlier "no merger" decision. afshanperween's Kaggle account may be used for private compute (notebooks and datasets) token verified 2026-11-21, stored at ~/.kaggle_team2/access_token (use KAGGLE_API_TOKEN="$(cat ~/.kaggle_team2/access_token)" only for commands meant for that account). Same push rules. albertoowais is still not a member; never use that token.

**Why:** these facts come from Kaggle pages, measurements and user decisions, not from the repo.

**How to apply:**
- `data/kickmix/kickmix.so` needs Python 3.13 + GLIBCXX_3.4.32. Use `bin/kmpy` / `bin/py313` (micromamba py3.13). PyPI kickmix 1.0.0 in `.venv` is bit-exact on the baselines.
- The Kaggle MCP is configured only for /home/sajid/Work/experiment. The CLI/Python API works here; `competitions pages` and `topics` need the Python API because of an argparse bug.
- Machine: 12 cores, 15 GB RAM with ~7 GB taken by other apps. DQI verify: `--max-workers 1`.
- Syed's builders (external/src/*_syed) can be run (user approved 2026-11-13). invsqrt rebuilds byte-exact in ~100 s with an exact prover.
- Kaggle upload must be named exactly `submission.zip`; one pending submission at a time.
- The metric rejects things local verifiers don't: qubit/bit id >= 699,050, duplicate files in the zip, and non-float or big-endian npz arrays.
- Competition data must not be redistributed (rules B.4b).

- 2026-11-23 lesson: the public leaderboard scores DQI at a hidden salt (not ""). Rerolling a DQI file against salt "" is useless, and any DQI file change redraws the public score (~50% chance of one failed shot, −0.15%). Predict scores from previous LB scores, not from salt-"" absolute cost.
