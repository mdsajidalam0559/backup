"""Special-column group systems (Session 7)."""
import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7"); sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver")
from spc import *
from gf import rank, rref, nullspace, solve
OUT25 = [o for o in range(30) if o % 6]
class ColSys:
    def __init__(self, E, rho, corr, dead_cells=None, shiftable=None):
        """corr: list of (n, side) correction operand-sides acting on this column (fan-out m_n, free function).
        shiftable: list of (n, side) whose sigma on this column is a free group shift (default: all non-correction sides)."""
        self.E, self.rho = E, rho; prods = E['prods']
        self.corr = corr; cn = set(n for n, _ in corr)
        if shiftable is None:
            shiftable = [(n, s) for n, p in enumerate(prods) for s in ('u', 'v') if p['kind'] != 'tail' and not (n in cn)]
            # halves not correcting on this column: both sides may shift; halves correcting here: none
        self.sh = shiftable
        self.Delta = delta(E, rho)[OUT25]               # 25 x 77
        M = np.array([p['m'][OUT25] for p in prods])     # nP x 25
        self.M = M
        # relations: functionals r on F^25 with r.m_n = 0 for all n  (products never touch them)
        self.rel = nullspace(M)
        # per-bank coefficient matrix: column for (n, side): m_n * (beta_n(h) if side=='u' else alpha_n(h))
        self.cols = []
        for n, s in self.sh:
            other = prods[n]['v' if s == 'u' else 'u']['a']
            self.cols.append((M[n], other))
        self.Cm = np.array([M[n] for n, _ in corr]).reshape(-1, 25)
        self.dead = dead_cells or {}    # h -> list of slots j (free bits 2..5 of slot j)
    def proj(self, h):
        """basis of functionals on F^25 that are 'real equations' at bank h: kill corrections, dead directions; mod relations"""
        kill = [c for c in self.Cm]
        for j in self.dead.get(h, []):
            for b in range(2, 6):
                e = np.zeros(30, np.uint8); e[6 * j + b] = 1; kill.append(e[OUT25])
        K = np.array(kill, np.uint8).reshape(-1, 25)
        F = nullspace(K) if len(K) else np.eye(25, dtype=np.uint8)     # functionals vanishing on killed directions
        # remove relations (functionals that are combos of rel are automatically satisfied) -> quotient
        if len(self.rel):
            base = self.rel.copy(); out = []
            for f in F:
                if rank(np.vstack([base, f])) > rank(base): base = np.vstack([base, f]); out.append(f)
            F = np.array(out, np.uint8).reshape(-1, 25)
        return F
    def bank_rows(self, h, F=None):
        """rows: F @ (A_h s + kappa) = F @ Delta_h ; returns (A_s, A_kappa, rhs)"""
        F = self.proj(h) if F is None else F
        A = np.array([(m * oth[h]) for m, oth in self.cols], np.uint8).T     # 25 x ns
        return (F.astype(np.int64) @ A) & 1, F, (F.astype(np.int64) @ self.Delta[:, h]) & 1
    def group_system(self, banks):
        rows_s, rows_k, rhs = [], [], []
        for h in banks:
            As, F, r = self.bank_rows(h)
            rows_s.append(As); rows_k.append(F); rhs.append(r)
        A = np.hstack([np.vstack(rows_s), np.vstack(rows_k)]); b = np.concatenate(rhs)
        return A, b
    def consistent(self, banks):
        A, b = self.group_system(banks)
        ra = rank(A); rab = rank(np.hstack([A, b[:, None]]))
        return ra == rab, A.shape[0], ra
