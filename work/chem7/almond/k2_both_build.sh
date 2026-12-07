#!/bin/bash
H=/home/sajid/Work/google_quantum_ai/work/chem7/port/sh; W=/home/sajid/Work/google_quantum_ai/work/chem7/almond
c=1
for p in p47 p17 p6 p4 p28; do
  ( R86_BATCHES=both bash $H/r86go.sh 2 $W/table_almond.npz $W/k2_prev/lp/L2/pairs/$p $W/k2_both/b/$p $c > /dev/null 2>&1 ) &
  c=$((c + 1))
done
wait; echo done > $W/k2_both/BUILD_DONE
