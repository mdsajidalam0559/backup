#!/bin/bash
# Persistent release watcher: every 5 min, log unseen release-like competition notebooks to alerts.log. Survives session restarts.
D=/home/sajid/Work/google_quantum_ai/work/tools; S=$D/seen_refs.txt; A=$D/alerts.log
touch $S $A; echo $$ > $D/watch_daemon.pid
while true; do
  cur=$(kaggle kernels list --competition google-verifiable-quantum-circuit-compilation --sort-by dateRun --page-size 20 2>/dev/null | sed -n '3,$p')
  if [ -n "$cur" ]; then
    new=$(echo "$cur" | awk '{print $1}' | grep -vxF -f $S)
    if [ -n "$new" ]; then
      echo "$new" >> $S
      hits=$(echo "$cur" | grep -F "$new" | grep -iE '33\.[2-9]|34\.|loader|dqi|invsqrt|table|cut|refit|portfolio' | grep -viE 'scan|campaign|measure|audit|survive|reproduction|starter|eda|anatomy|floor')
      [ -n "$hits" ] && echo "$hits" | while read -r l; do echo "$(date '+%F %T') $l" >> $A; done
    fi
  fi
  sleep 300
done
