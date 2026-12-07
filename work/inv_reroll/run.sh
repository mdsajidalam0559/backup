cd /home/sajid/Work/google_quantum_ai/data/verifiers
for t in a c d e; do
  /home/sajid/Work/google_quantum_ai/.venv/bin/python -m invsqrt.verify_submission_invsqrt /home/sajid/Work/google_quantum_ai/work/inv_reroll/r_$t.kmb > /home/sajid/Work/google_quantum_ai/work/inv_reroll/r_$t.json 2>/home/sajid/Work/google_quantum_ai/work/inv_reroll/r_$t.err
  python3 -c "import json;d=json.load(open('/home/sajid/Work/google_quantum_ai/work/inv_reroll/r_$t.json'));print('$t',d['status'],repr(d['score']),d['toffoli_count'],d['t_count'])"
done
