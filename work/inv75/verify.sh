#!/bin/bash
# verify.sh FILE.kmb OUT.json [extra verifier args]  -- official invsqrt verifier, 3 workers, nice'd
f=$(readlink -f "$1"); o=$(readlink -f "$2"); shift 2
cd /home/sajid/Work/google_quantum_ai/data/verifiers && nice -n 15 /home/sajid/Work/google_quantum_ai/.venv/bin/python -m invsqrt.verify_submission_invsqrt "$f" --max-workers 3 "$@" > "$o" 2> "$o.err"
cat "$o"
