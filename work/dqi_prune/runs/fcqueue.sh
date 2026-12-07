#!/bin/bash
cd /home/sajid/Work/google_quantum_ai/work/dqi_prune
for L in "$@"; do grep -q "^$L salt=salt0" runs/fc_summary.txt || ./fullcheck.sh $L "" >> runs/fc_summary.txt 2>&1; done
