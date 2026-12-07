#!/bin/bash
# fullcheck.sh LABEL SALT : build e368+tag LABEL, psim on its verifier-exact inputs at SALT (failures), log to runs/fc_LABEL_SALT.log
cd /home/sajid/Work/google_quantum_ai/work/dqi_prune
L=$1; S="$2"; ST=${S:-salt0}
F=build/e368_$L.kmb
[ -f $F ] || ../../.venv/bin/python -c "
import sys; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/tb_dqi'); import tickets
a=open('build/e368.kmb','rb').read(); print(tickets.with_tags(a,['$L'],'$F'))" > /dev/null
SHA=$(sha256sum $F | cut -d' ' -f1)
../../.venv/bin/python ../tb_dqi/sim/gen_inputs.py $F runs/in_tmp_$L.bin verifier --salt "$S" --procs 2 --sha $SHA > /dev/null 2>&1
sim/psim $F runs/in_tmp_$L.bin runs/fc_${L}_$ST.out 2 1 2> runs/fc_${L}_$ST.err > runs/fc_${L}_$ST.log
rm -f runs/in_tmp_$L.bin
echo "$L salt=$ST sha=$SHA $(cat runs/fc_${L}_$ST.log) fails: $(grep -c FAIL runs/fc_${L}_$ST.err)"
