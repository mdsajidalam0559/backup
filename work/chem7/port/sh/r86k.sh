#!/bin/bash
# chem7 adaptation of the r86() function of ThemBones' tools/sh/chem_c4_port4.sh (Apache-2.0, credit ThemBones):
# one 24-output wired loader K on TABLE through loader2 -> census -> R86 form builds; paths rewired, cores from CL.
#   CL="4 5" bash r86k.sh K TABLE WORKDIR   [R86_BATCHES=none|own|both, default none = neighbours untouched]
K=$1; TB=$2; w=$3
H=/home/sajid/Work/google_quantum_ai/work/chem7/port/sh
export PY=/home/sajid/Work/google_quantum_ai/.venv/bin/python
CA=($CL); NC=${#CA[@]}
export R86_BATCHES=${R86_BATCHES:-none} C4_DEAD_BATCHES=${R86_BATCHES:-none}
log() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a $w/r86k.log; }
mkdir -p $w
log "k$K start table $TB batches $R86_BATCHES cores ${CA[*]}"
( export CHEM_HB=77 C4_DROP=1 MAXP=${R86_MAXP:-48} SAMPLES=${SAMPLES:-150} CL="${CA[*]}" C4_T1=148 C4_DEAD_ROW=3:2:72 \
    C4_DEAD_ROW_TRIALS=100 C4_DEAD_OUT=EMIT && bash $H/loader2.sh $K 0 0 $TB $w/lp ) > $w/loader2.out 2>&1
log "k$K row24b: $(grep -h -E 'SUCCESS|end without' $w/lp/L$K/run.log | tail -n 1 | cut -c1-100); pairs $(ls -d $w/lp/L$K/pairs/p* 2>/dev/null | wc -l)"
i=0
for p in $(ls -d $w/lp/L$K/pairs/p* 2>/dev/null); do
  ( CENSUS_ONLY=1 bash $H/r86go.sh $K $TB $p $w/s/$(basename $p) ${CA[$((i % NC))]} > /dev/null 2>&1 ) &
  i=$((i + 1)); [ $((i % NC)) = 0 ] && wait
done
wait
best=$(for d in $w/s/p*; do n=$(sed -n 's/.*census: \([0-9]*\) \([0-9]*\) .*/\2/p' $d/r86go.log 2>/dev/null | head -n 1); \
  [ -n "$n" ] && [ "$n" -gt 0 ] && echo "$n $(basename $d)"; done | sort -n -r | head -n ${NBEST:-6} | awk '{print $2}')
log "k$K deliverable pairs: $(echo $best)"
j=0
for p in $best; do
  ( bash $H/r86go.sh $K $TB $w/lp/L$K/pairs/$p $w/b/$p ${CA[$((j % NC))]} > /dev/null 2>&1 ) &
  j=$((j + 1)); [ $((j % NC)) = 0 ] && wait
done
wait
for p in $best; do grep -h "DONE\|loader" $w/b/$p/r86go.log 2>/dev/null | tail -n 2 | sed "s#^#$p: #" | tee -a $w/r86k.log; done
grep -h -o -E 'CLOSED [0-9]+ products, emit_c4 toffoli [0-9]+' $w/lp/L$K/pairs/p*/b1.log $w/b/p*/hook_*.log 2>/dev/null | sort -t' ' -k6 -n | head -n 3 | sed 's/^/best: /' | tee -a $w/r86k.log
log "k$K end"
