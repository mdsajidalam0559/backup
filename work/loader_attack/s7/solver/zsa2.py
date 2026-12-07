"""zsa with targeted moves: make a near-good c (kernel 1) good by re-solving one row of G."""
import sys; sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
from zsa import *
def Pc(S, c):
    """21 x l matrix: functional basis row r restricted to c (x) y"""
    A3 = S.A.reshape(S.m0, S.o, S.l)
    return (np.einsum('o,rol->rl', c.astype(np.int64), A3.astype(np.int64)) & 1).astype(np.uint8)
def targeted(S, G, k, rng, tries=8):
    cand = np.nonzero(k == 1)[0]
    if len(cand) == 0: return None
    ci = rng.choice(cand); c = S.cbits[ci].astype(np.uint8); Pm = Pc(S, c)      # m0 x l
    Mc = (G.astype(np.int64) @ Pm) & 1                                         # a x l
    i = rng.integers(S.a); others = np.delete(Mc, i, 0)
    Ro = rref(others)[0]
    if len(Ro) > S.l - 2: return None
    # need g Pm in span(Ro): g Pm N^T = 0 where N = nullspace(Ro) (functionals killing span)
    Nn = nullspace(Ro)                                                         # (l - r) x l
    cons = (Pm.astype(np.int64) @ Nn.T) & 1                                    # m0 x (l-r)
    sol = nullspace(cons.T)                                                    # g with g.cons = 0
    if len(sol) == 0: return None
    G2 = G.copy(); G2[i] = (rng.integers(0, 2, len(sol)) @ sol) & 1
    if rank(G2) < S.a: return None
    return G2
def run2(C, o, l, a, seed, secs, T0=3.0, ptarget=0.5, log=print):
    rng = np.random.default_rng(seed); S = ZS(C, o, l, a, rng)
    k = S.kd(S.G); sc = score(k); best = (sc, int((k >= 2).sum()), S.G.copy()); t0 = time.time(); it = 0
    while time.time() - t0 < secs:
        it += 1
        G2 = targeted(S, S.G, k, rng) if rng.random() < ptarget else None
        if G2 is None:
            G2 = S.G.copy(); i = rng.integers(a)
            if rng.random() < 0.5: G2[i, rng.integers(S.m0)] ^= 1
            else: G2[i] = rng.integers(0, 2, S.m0)
            if rank(G2) < a: continue
        k2 = S.kd(G2); s2 = score(k2)
        T = T0 * max(0.05, 1 - (time.time() - t0) / secs)
        if s2 >= sc or rng.random() < np.exp((s2 - sc) / T):
            S.G, sc, k = G2, s2, k2
            if sc > best[0]: best = (sc, int((k >= 2).sum()), G2.copy())
        if it % 2000 == 0: log(f'it {it} t {time.time()-t0:.0f} score {sc} good {(k>=2).sum()} k1 {(k==1).sum()} best_good {best[1]}')
    return best, S
if __name__ == '__main__':
    z = np.load(sys.argv[1]); b = int(sys.argv[2]); a = int(sys.argv[3]); seed = int(sys.argv[4]); secs = float(sys.argv[5])
    C = z[f'C{b}']; o = int(z[f'o{b}']); l = int(z[f'l{b}'])
    best, S = run2(C, o, l, a, seed, secs, log=lambda s: print(s, flush=True))
    print('BEST good', best[1], products_from(S, best[2])[1:] )
