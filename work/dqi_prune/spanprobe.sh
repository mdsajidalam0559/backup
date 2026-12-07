#!/bin/bash
# spanprobe.sh OUT T1 T2 ... (<=8 times): dump all 900 wires at each op for runs/span34.bin
cd /home/sajid/Work/google_quantum_ai/work/dqi_prune
OUT=$1; shift; P=""; MAX=0
for T in "$@"; do for c in 0 1 2 3 4 5 6 7; do L=$(seq -s, $((c*113)) $(( c==7 ? 899 : c*113+112 ))); P="$P;$T:$L"; done; [ $T -gt $MAX ] && MAX=$T; done
P=${P#;}; KMBSIM_STOP=$((MAX+1)) PSIM_PROBE="$P" PSIM_PROBE_OUT=$OUT sim/psim ../v6/stage/dqi.kmb runs/span34.bin runs/x.out 1 1 > /dev/null 2>&1
