#!/bin/bash
# usage: tworker.sh i n  (stage 1: first 100 batches)
cd /home/sajid/Work/google_quantum_ai/work/dqi_prune
while true; do
  ../../bin/kmpy tscreen.py runs/e368_red.kmb runs/sha_e368_500.tsv runs/t1_e368_w$1.tsv --worker $1 --nworkers $2 --batches 100 >> runs/tworker_$1.log 2>&1
  [ -f runs/STOP ] && break
  n=$(cat runs/t1_e368_w*.tsv 2>/dev/null | wc -l); [ "$n" -ge 499 ] && break
  sleep 20
done
