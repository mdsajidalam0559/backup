# Resume sheet (active tracks) — read this after a session restart or usage-limit stop

Updated: 2026-11-25 ~18:30 IST. Heavy compute = private Kaggle only (user rule). Submissions: since 2026-11-28 verified builds that beat the best are auto-submitted (standing user OK).

## Active tracks
| Track | Notes / state | Resume action |
|---|---|---|
| Dead-word block loaders (Session 7: loaders 14, 2, 4, 6, 10) | `work/loader_attack/s7/` NOTES + Session 7 section in loader_attack/NOTES.md | Message the s7 agent (agent id a91cfa301cb72a44c) to resume from NEXT STEP; else new Opus agent on those notes |
| (PAUSED) Algebraic MinRank solver (restart loaders, N=95) | `work/loader_attack/s6/NOTES.md` (NEXT STEP + CHECKPOINT with Kaggle kernel refs), Session 6 in `work/loader_attack/NOTES.md` | Message the s6 agent (agent id a805533b8cba274ed) to resume from NEXT STEP; if unavailable, start a new Opus agent pointed at those notes |
| (2026-11-28) 36-qubit invsqrt on b08370f2 (3rd attempt) — ✅ NO-GO at Gate 0 | `work/inv36c/NOTES.md`: budget +45.6 Toffoli-eq/shot; cheapest local fixes ≥ ~+250 (forward divider in-place carries alone ≥ +150); k wires hold no redundancy (x vs 4x differ only in k0, re-checked by me) | Only a new multi-day generator (drop a root-bit garbage wire, or joint (n,k) encoding); low odds |
| (2026-11-28) DQI scoping: Horiguchi–Koetter + reverse-trade — ✅ both NO-GO | `work/dqi_scope/NOTES.md` | Closed; loose thread = wider kit kernel variants in idle-wire spans (days, low odds) |
| (2026-11-27) invsqrt 75e4 optimisation — CLOSED (no local gain) | `work/inv75/NOTES.md` | Reuse its screen (mkjob.py: fullrot/tswap/delscan/armscan) on any NEW public invsqrt |
| (2026-11-27) Loader −1 vs v22 (Session 8) — PARKED | Session 8 in `work/loader_attack/NOTES.md`: no −1 without a window-loader builder (multi-day). zs8-b1L DONE 11-28: best 25 good (target 44), 4 runs 20-25, plateaued at 8.7M its ✅ fails | Closed; resume only if the user wants the builder |
| (2026-11-27) Cheaper chemistry shape — STOPPED at Gate 1 (best 22.31 mHa vs 12.2 needed) | `work/chem_shape/NOTES.md` | Reopen only with a new fitting method |
| (2026-11-27) Live-word descent on more batches — STOPPED at Gate 0 | `work/word_descent/NOTES.md` | Reopen only with a full loader re-solver (multi-day); stack goodpjw's future descents instead |
| Release watcher (persistent daemon) — NOTE 2026-11-29: died with a reboot (unit gone ~03:50-19:41); after any restart run `systemctl --user is-active qcc-watch` FIRST | `work/tools/watch_daemon.sh` (pid in watch_daemon.pid; alerts → `work/tools/alerts.log`; seen list seen_refs.txt). Survives session restarts. | After a restart: check `systemctl --user is-active qcc-watch` (if inactive: `systemd-run --user --unit=qcc-watch --collect bash /home/sajid/Work/google_quantum_ai/work/tools/watch_daemon.sh`; nohup/setsid daemons get killed with the Claude session), read new lines of alerts.log, and re-arm the in-session notifier (wait for alerts.log to grow). On alert: download, official chem verify, careful step (gap target ≥ 1.5e-11), build vNN, ask user |
| v18 scoring | ref from `kaggle competitions submissions` | check score/rank; log in KNOWLEDGE_BASE.md |

## Current best files (v24 submitted 2026-11-27, expected 33.28990; work/v24/stage/; refit template work/tbchem_w30/)

## Older (v18 = 33.24213, rank 30 on 2026-11-25)
- `work/v19/stage/` : 3,306 loaders (goodpjw2008 v19-era) + our refit (λ 46.91426576688, cost 249,131,640.358) + DQI b183c793 + invsqrt 6b59. (v18 = 3,315 set.)
  + DQI 6f78ecdd (public-clean draw) + invsqrt 6b59 (official 60,927.548).
- Refit template for a new table: copy `work/tbchem_s15/` (model.py SRC, write_sub.py SRCDIR/OUT, step.py/opt.py targets).

## Closed (don't redo): see KNOWLEDGE_BASE.md top entries.
