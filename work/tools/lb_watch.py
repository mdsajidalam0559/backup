"""One leaderboard check: log our rank, alert on medal changes, rank slides and new score levels above us.

Usage: python -I lb_watch.py LEADERBOARD.csv
Appends a status line to lb.log and alert lines to alerts.log; keeps state in lb_state.json.
"""
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parent
TEAM = "17357995"
STATE, LOG, ALERTS = D / "lb_state.json", D / "lb.log", D / "alerts.log"
SLIDE = 50          # alert when rank worsens by this much since the last rank alert
CLUSTER = 3         # a score held by this many teams above us counts as a public level


def medal(rank, n):
    gold = 10 + int(0.002 * n)
    if rank <= gold:
        return "gold"
    if rank <= int(0.05 * n):
        return "silver"
    if rank <= int(0.10 * n):
        return "bronze"
    return "none"


def main():
    rows = list(csv.reader(open(sys.argv[1], encoding="utf-8-sig")))[1:]
    n = len(rows)
    me = next(((i + 1, r) for i, r in enumerate(rows) if r[1] == TEAM), None)
    if me is None:
        return
    rank, score = me[0], me[1][4]
    sc = float(score)
    gold_line = rows[10 + int(0.002 * n) - 1][4]
    silver_line = rows[int(0.05 * n) - 1][4]
    m = medal(rank, n)
    levels = {s: c for s, c in Counter(r[4] for r in rows).items() if float(s) > sc and c >= CLUSTER}
    top_level = max(levels, key=float) if levels else "-"

    now = time.strftime("%F %T")
    with open(LOG, "a") as f:
        f.write(f"{now} rank {rank}/{n} score {score} medal {m} gold {gold_line} silver {silver_line} "
                f"levels_above {len(levels)} top_level {top_level}\n")

    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    alerts = []
    if st:
        if score != st.get("score"):
            alerts.append(f"LB our score {st.get('score')} -> {score}, rank {rank}/{n}")
        if m != st.get("medal"):
            alerts.append(f"LB medal {st.get('medal')} -> {m} (rank {rank}/{n}, silver line {silver_line})")
        if rank - st.get("alert_rank", rank) >= SLIDE:
            alerts.append(f"LB rank slid {st['alert_rank']} -> {rank}/{n} (silver line {silver_line}, gold {gold_line})")
            st["alert_rank"] = rank
        new_levels = sorted((s for s in levels if s not in st.get("levels", [])), key=float, reverse=True)
        if new_levels:
            alerts.append("LB new score levels above us: " +
                          ", ".join(f"{s} x{levels[s]}" for s in new_levels[:5]) + f" (we are {score} rank {rank})")
    if not st or score != st.get("score") or rank < st.get("alert_rank", rank):
        st["alert_rank"] = rank
    st.update(score=score, medal=m, rank=rank, levels=sorted(levels, key=float))
    STATE.write_text(json.dumps(st))
    if alerts:
        with open(ALERTS, "a") as f:
            for a in alerts:
                f.write(f"{now} {a}\n")


if __name__ == "__main__":
    main()
