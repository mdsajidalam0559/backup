#!/usr/bin/env bash
# emit_inj.sh OUTDIR SRC [extra env]: one FC emit (same env as fc_stack.sh) from a source copy; cfg = dq18c's.
set -u
H=/home/sajid/Work/google_quantum_ai/work/inv_gen/fc/home; O=$1; SRC=$2
S=/tmp/claude-1000/-home-sajid-Work-google-quantum-ai/34294d58-0a55-4c10-a2d8-6a86e66aa0bd/scratchpad/fcnb
mkdir -p $O; cp $H/qcc/ws/f9_i1/cfg/cfg_dq18c.json $O/cfg.json; cp $H/qcc/ws/invsqrt_fc/best/r59b0/angles.json $O/
export HOME=$H R41_XT=MAIN C1ADD=1 C1PRED=ctop C1UNDO=1 C1MIX=1 C1CCZ=1 C1MIXBEST=1 "FCGEN=7,3,0;9,3,1" R41_XC=DIV1 FXACCCAP=30 NUMBA_CACHE_DIR=$S/nb_inj R55_NET=$H/qcc/ws/invsqrt_fc/best/r59b0/router.json I39_CAPS= PYTHONDONTWRITEBYTECODE=1 S5LEND=1
cd $S && $H/qcc/.venv/bin/python -I $H/Quantum/tools/r64_inv_stack_xcrun.py emit $SRC $O $O/angles.json $O/cfg.json > $O/emit.log 2>&1
echo rc $?; grep -E "INJ|emit |Traceback|Error|assert" $O/emit.log | cut -c1-250
