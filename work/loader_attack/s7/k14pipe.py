"""k14 special-column re-solve pipeline (Session 7).  x_g = (s_g in F^ns, kappa_g in F^25) per base group g = 0..4."""
import sys, pickle, itertools; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver")
from colmodel import *
V19 = '/home/sajid/Work/google_quantum_ai/work/v19/stage/dfthcsos/submission.npz'
EVEN_T3 = [(), (1, 2), (1, 3), (2, 3)]
EVEN_T4 = [(), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4), (1, 2, 3, 4)]
class Col:
    def __init__(self, E, rho, corr, drop, dead_cells):
        cs = ColSys(E, rho, corr, dead_cells=dead_cells)
        keep = [i for i, (n, s) in enumerate(cs.sh) if n not in drop]
        cs.sh = [cs.sh[i] for i in keep]; cs.cols = [cs.cols[i] for i in keep]
        self.cs = cs; self.cm = ColModel(cs); self.ns = len(cs.sh); self.rho = rho
        self.F = [cs.proj(h) for h in range(76)]
        self.A = [np.array([(m * oth[h]) for m, oth in cs.cols], np.uint8).T for h in range(76)]   # 25 x ns
        R = np.vstack([np.hstack([(self.F[h].astype(np.int64) @ self.A[h]) & 1, self.F[h]]) for h in range(76)]).astype(np.uint8)
        from isdk import reduce_cols
        _, self.keep = reduce_cols(R); self.N = len(self.keep)
    def K(self, sig):
        """25 x ns matrix: cross(g, i) = K(sigma^i) s_g"""
        Km = np.zeros((25, self.ns), np.uint8)
        for pu, pv, n in self.cm.pairs:
            m = self.cs.M[n]
            if sig[pu]: Km[:, pv] ^= m
            if sig[pv]: Km[:, pu] ^= m
        return Km
    def vrows(self, h, g, S, known):
        """rows (e x N) and rhs for bank h with pattern S (g in S unknown group; known: i -> (sigma_i, kappa_i))"""
        F = self.F[h].astype(np.int64); others = [i for i in S if i != g]
        L = self.A[h].astype(np.int64).copy(); rhs = self.cs.Delta[:, h].astype(np.int64).copy()
        for i in others:
            si, ki = known[i]
            L ^= self.K(si); rhs ^= (self.A[h].astype(np.int64) @ si) & 1; rhs ^= ki
        sigk = {i: known[i][0] for i in others}
        if len(others) >= 2: rhs ^= self.cm.cross(sigk, tuple(others))
        Rw = np.hstack([(F @ L) & 1, F])[:, self.keep].astype(np.uint8); b = ((F @ rhs) & 1).astype(np.uint8)
        return Rw, b
    def solve_group(self, members, known):
        """members: list of (h, S); unknown group g = common element not in known; returns (sigma, kappa) or None"""
        rows, rhs = [], []
        for h, S in members:
            g = [i for i in S if i not in known]; assert len(g) == 1
            Rw, b = self.vrows(h, g[0], S, known); rows.append(Rw); rhs.append(b)
        A = np.vstack(rows); b = np.concatenate(rhs); x = solve(A, b)
        if x is None: return None
        full = np.zeros(self.ns + 25, np.uint8); full[self.keep] = x
        return full[:self.ns], full[self.ns:]
    def check(self, h, S, known):
        """residual of bank h under pattern S with all groups known -> True if in kill space"""
        F = self.F[h].astype(np.int64); r = self.cs.Delta[:, h].astype(np.int64).copy()
        for i in S: r ^= (self.A[h].astype(np.int64) @ known[i][0]) & 1; r ^= known[i][1]
        if len(S) >= 2: r ^= self.cm.cross({i: known[i][0] for i in S}, tuple(S))
        return not ((F @ r) & 1).any()
def load_k14():
    Z = load_npz(V19); dead = dead_mask(Z); L = pickle.load(open('/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/gp19_desc.pkl', 'rb'))
    E = extract(L[14], words(V19), 14)
    cols = {6: Col(E, 6, [(120, 'u'), (122, 'u')], {123}, deadcells_for(dead, 14, 6)),
            9: Col(E, 9, [(121, 'u'), (122, 'v')], {123}, deadcells_for(dead, 14, 9))}
    return Z, dead, L, E, cols
