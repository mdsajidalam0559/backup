#!/bin/bash
# reruns the from-scratch solves sequentially; each appends its result line to sat_results.txt
cd /home/sajid/Work/google_quantum_ai/work/loader_attack
P=../../.venv/bin/python
for job in "14 47 2400" "14 46 2400 dead"; do
  echo "START esat.py $job $(date +%H:%M:%S)" >> sat_results.txt
  timeout 1500 $P esat.py $job threads=4 2>&1 | tail -3 >> sat_results.txt
  echo "END esat.py $job rc=$? $(date +%H:%M:%S)" >> sat_results.txt
done
