#!/bin/bash
# stage_best.sh LABEL : copy build/e368_LABEL.kmb to best/dqi.kmb with its psim + screen results
cd /home/sajid/Work/google_quantum_ai/work/dqi_prune
L=$1; mkdir -p best
cp build/e368_$L.kmb best/dqi.kmb
sha256sum best/dqi.kmb > best/SHA256
cp runs/fc_${L}_salt0.log best/psim_salt0.log; cp runs/fc_${L}_salt0.err best/psim_salt0.err
grep -h "^$L" runs/t1_e368_w*.tsv runs/t2_e368_w*.tsv > best/tscreen.tsv
ls -la best
