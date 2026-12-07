"""A/B: emit the shipped public plans (k=1..14) with the original and the parameterized emitter; compare bytes; prove."""
import sys, json, subprocess, hashlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
which = sys.argv[1]
root = HERE / '_orig' if which == 'orig' else HERE
for d in ('compiler', 'scripts', 'verification'):
    sys.path.insert(0, str(root / d))
from planner import complete_words
from emit_plan import emit
from prove_loader_branches import prove_one
W = np.load(HERE / 'submission.npz')['angle_words']
Wc = complete_words(W.astype(np.uint8))
out = HERE / f'out_ab_{which}'
for k in range(1, 15):
    f = HERE / f'plans/angle_k_{k}.json'
    s = json.loads(f.read_text())
    try:
        rep = emit(s, Wc, out / f'angle_k_{k}.kmx')
        pr = [prove_one(out / f'angle_k_{k}.kmx', W.astype(np.int64), k, rev) for rev in (False, True)]
        print(k, rep['toffoli_count'], rep['num_qubits'], hashlib.sha256((out / f'angle_k_{k}.kmx').read_bytes()).hexdigest()[:16], 'proved', flush=True)
    except Exception as e:
        print(k, 'FAIL', type(e).__name__, str(e)[:200], flush=True)
