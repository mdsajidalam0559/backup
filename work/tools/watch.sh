#!/bin/bash
# exit when a competition notebook ref appears that is not in the seen list (new notebook, not a rerun)
S=/home/sajid/Work/google_quantum_ai/work/tools/seen_refs.txt
kaggle kernels list --competition google-verifiable-quantum-circuit-compilation --sort-by dateRun --page-size 80 2>/dev/null | sed -n '3,$p' | awk '{print $1}' >> $S
sort -u $S -o $S; echo "seen $(wc -l < $S) refs"
for i in $(seq 1 180); do
  sleep 300
  cur=$(kaggle kernels list --competition google-verifiable-quantum-circuit-compilation --sort-by dateRun --page-size 15 2>/dev/null | sed -n '3,$p')
  new=$(echo "$cur" | awk '{print $1}' | grep -vxF -f $S)
  if [ -n "$new" ]; then
    hits=$(echo "$cur" | grep -F "$new" | grep -iE '33\.1[7-9]|33\.[2-9]|loader|dqi|invsqrt|table|cut|refit|portfolio')
    echo "$new" >> $S
    if [ -n "$hits" ]; then echo "NEW RELEASE-LIKE NOTEBOOK(S) at $(date):"; echo "$hits"; exit 0; fi
  fi
done
echo "no new notebook in 15 h"
