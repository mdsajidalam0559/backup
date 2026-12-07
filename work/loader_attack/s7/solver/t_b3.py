import sys; sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
from bgreedy import *
z = np.load(sys.argv[1]); b = int(sys.argv[2]); seed = int(sys.argv[3]); top = int(sys.argv[4]) if len(sys.argv) > 4 else 20
C = z[f'C{b}']; o = int(z[f'o{b}']); l = int(z[f'l{b}'])
C = rref(C)[0]
st = run(C, o, l, seed=seed, top=top, maxsteps=int(sys.argv[5]) if len(sys.argv) > 5 else 3)
