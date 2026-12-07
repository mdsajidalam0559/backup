"""Plan + emit + prove one public loader (k=8) from scratch with Syed's research planner (fork test)."""
import sys, json, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'scripts'))
import compile_loaders as C
W = np.load(HERE / 'submission.npz')['angle_words']
t = time.time()
r = C.compile_one(W, int(sys.argv[1]) if len(sys.argv) > 1 else 8, HERE / 'out', time_limit=float(sys.argv[2]) if len(sys.argv) > 2 else 120)
print('RESULT', json.dumps(r), f'{time.time() - t:.0f} s')
