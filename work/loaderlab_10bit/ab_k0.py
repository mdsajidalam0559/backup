import sys, json, hashlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
which = sys.argv[1]; root = HERE / '_orig' if which == 'orig' else HERE
for d in ('compiler', 'scripts', 'verification'): sys.path.insert(0, str(root / d))
from planner import complete_words
from emit_k0 import emit
from prove_loader_branches import prove_one
W = np.load(HERE / 'submission.npz')['angle_words']; Wc = complete_words(W.astype(np.uint8))
out = HERE / f'out_ab_{which}' / 'angle_k_0.kmx'
rep = emit(json.loads((HERE / 'plans/angle_k_0.json').read_text()), Wc, out)
for rev in (False, True): prove_one(out, W.astype(np.int64), 0, rev)
print(rep['toffoli_count'], rep['num_qubits'], hashlib.sha256(out.read_bytes()).hexdigest()[:16], 'proved')
