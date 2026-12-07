#!/bin/bash
# Leaderboard watcher: every 15 min download the public LB and run lb_watch.py (logs to lb.log, alerts to alerts.log).
D=/home/sajid/Work/google_quantum_ai/work/tools
echo $$ > $D/lb_daemon.pid
while true; do
  T=$(mktemp -d /tmp/qcc_lb_XXXXXX)
  if timeout 120 kaggle competitions leaderboard google-verifiable-quantum-circuit-compilation --download -p "$T" >/dev/null 2>&1; then
    (cd "$T" && unzip -q -o ./*.zip 2>/dev/null)
    C=$(ls "$T"/*.csv 2>/dev/null | head -1)
    [ -n "$C" ] && python3 -I $D/lb_watch.py "$C"
  fi
  rm -r -- "$T"
  sleep 900
done
