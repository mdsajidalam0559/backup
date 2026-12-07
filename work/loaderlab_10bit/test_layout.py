# Modified 2026 for parameterized address layouts: new test driver (not part of the original source).
"""Plan + emit + prove one loader for a synthetic A-row table = first A rows of the public table,
then simulate it the official way.  usage: test_layout.py <A> [k=8] [local_search_seconds=120] [top_down_seconds=900]"""
import sys, json, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'scripts'))
import compile_loaders as C
import layout
A = int(sys.argv[1]); k = int(sys.argv[2]) if len(sys.argv) > 2 else 8
W = np.load(HERE / 'submission.npz')['angle_words'][:A]
L = layout.for_addresses(A); print('LAYOUT', json.dumps(L.describe()), flush=True)
out = HERE / f'out_A{A}'; out.mkdir(exist_ok=True); np.save(out / 'words.npy', W)
t = time.time()
r = C.compile_one(W, k, out, time_limit=float(sys.argv[3]) if len(sys.argv) > 3 else 120,
                  td_time_limit=float(sys.argv[4]) if len(sys.argv) > 4 else 900)
print('RESULT', json.dumps(r), f'{time.time() - t:.0f} s', flush=True)
assert r['selection_qubits'] == (A - 1).bit_length()
from official_style_check import check
print('OFFICIAL_STYLE', json.dumps(check(out / f'angle_k_{k}.kmx', W, k)), flush=True)
