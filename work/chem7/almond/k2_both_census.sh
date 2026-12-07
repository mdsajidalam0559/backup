#!/bin/bash
# census of the R86 form for k2 with dead words of batches 1 AND 2 on k2_prev's 48 pairs
H=/home/sajid/Work/google_quantum_ai/work/chem7/port/sh; W=/home/sajid/Work/google_quantum_ai/work/chem7/almond
CA=(1 2 3 4 5); i=0
for p in $(ls -d $W/k2_prev/lp/L2/pairs/p*); do
  ( R86_BATCHES=both CENSUS_ONLY=1 bash $H/r86go.sh 2 $W/table_almond.npz $p $W/k2_both/s/$(basename $p) ${CA[$((i % 5))]} > /dev/null 2>&1 ) &
  i=$((i + 1)); [ $((i % 5)) = 0 ] && wait
done
wait; echo done > $W/k2_both/CENSUS_DONE
