import sys, json, numpy as np, time
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
from dfthcsos import verify as V
src = '/home/sajid/Work/google_quantum_ai/external/thembones_milestone-set/set/dfthcsos/submission.npz'
z = np.load(src)
for k in z.files: print(k, z[k].dtype, z[k].shape, z[k].dtype.byteorder)
t=time.time()
inp = V.load_inputs(src)
m = V.evaluate_words(inp, z['angle_words'], z['tree_edges'], 7)
print(json.dumps(m, indent=1), time.time()-t)
w = z['W']; print('w zeros', (w==0).sum(), 'min |w|', np.abs(w[w!=0]).min(), 'H1_I', z['H1_I'], 'aw range', z['angle_words'].min(), z['angle_words'].max())
