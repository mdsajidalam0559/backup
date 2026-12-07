#!/bin/bash
# screen.sh n sha : value/phase screening of label n on both salts with kmbsim (verifier-exact shots)
n=$1; sha=$2; D=data/screen; mkdir -p $D
for salt in "" "alt-salt-1"; do
  tag=${salt:-salt0}
  ../../bin/kmpy sim/gen_inputs.py data/e1_ticket.kmb $D/in_$n.bin verifier --sha $sha --salt "$salt" --procs 3 > /dev/null
  r=$(sim/kmbsim data/e1_ticket.kmb $D/in_$n.bin $D/out_${n}_$tag.out 3 2> $D/log_${n}_$tag.txt)
  rm -f $D/in_$n.bin
  echo "label $n salt $tag : $r" >> $D/results.txt
  if ! echo "$r" | grep -q "value_err 0 phase_err 0"; then echo "label $n FAIL at $tag" >> $D/results.txt; exit 1; fi
done
echo "label $n CLEAN BOTH" >> $D/results.txt
