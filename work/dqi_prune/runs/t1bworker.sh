#!/bin/bash
# stage 1b: r0200..r0999, first 100 batches. usage: t1bworker.sh i n
cd /home/sajid/Work/google_quantum_ai/work/dqi_prune
while true; do
  awk -F'\t' '{n=substr($1,2)+0; if (n>=200 && n<=999) print}' runs/sha_e368.tsv > runs/sha_s1b_w$1.tsv
  ../../bin/kmpy tscreen.py runs/e368_red.kmb runs/sha_s1b_w$1.tsv runs/t1b_e368_w$1.tsv --worker $1 --nworkers $2 --batches 100 >> runs/t1bworker_$1.log 2>&1
  [ -f runs/STOP1B ] && break
  n=$(cat runs/t1b_e368_w*.tsv 2>/dev/null | wc -l); [ "$n" -ge 800 ] && break
  sleep 30
done
