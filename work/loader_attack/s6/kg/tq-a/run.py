"""Session 6 toy toolkit: generic (e,d,h) pair-span / W instances, count bound, voting greedy (port of s5),
and a Kipnis-Shamir-style W model for CryptoMiniSat (high factors eliminated exactly).
Instance: T in F^e x F^d x F^h; find N products (s in F^e, plane Y in F^d) with C = colspace(T_(ed x h)) inside
span{s (x) y}. Equivalently Phi (m x ed, m = ed-2N) inside Psi = ann(C) with Phi(s,y)=0 on every product plane."""
import numpy as np, math, itertools, time, sys

def rref(M):
    M = (np.array(M, dtype=np.uint8) & 1).copy(); r = 0; piv = []
    R, Cn = M.shape
    for c in range(Cn):
        if r == R: break
        p = np.nonzero(M[r:, c])[0]
        if len(p) == 0: continue
        p = p[0] + r
        if p != r: M[[r, p]] = M[[p, r]]
        nz = np.nonzero(M[:, c])[0]; nz = nz[nz != r]
        if len(nz): M[nz] ^= M[r]
        piv.append(c); r += 1
    return M[:r], piv
def rank(M): return len(rref(M)[1]) if np.size(M) else 0
def nullspace(M):
    M = np.array(M, dtype=np.uint8); n = M.shape[1]
    R, piv = rref(M); ps = set(piv)
    free = [c for c in range(n) if c not in ps]
    out = np.zeros((len(free), n), np.uint8)
    for i, f in enumerate(free):
        out[i, f] = 1
        for r, p in enumerate(piv):
            if R[r, f]: out[i, p] = 1
    return out

def nplanes(d): return (2**d - 1) * (2**d - 2) // 6
def lg_fact(n): return math.lgamma(n + 1) / math.log(2)
def slack(e, d, h, N):
    """log2(#solutions) heuristic for the W problem (Session 5 count, W form)."""
    w = 2 * N - h; m = e * d - 2 * N
    if w < 0: return -1e9
    if m <= 0: return 1e9
    return w * m + N * (e + math.log2(nplanes(d))) - lg_fact(N) - 2 * m * N

def vecs(d): return np.array([[(v >> i) & 1 for i in range(d)] for v in range(2**d)], np.uint8)

class Inst:
    def __init__(self, T):
        self.T = T.astype(np.uint8); self.e, self.d, self.h = T.shape
        U = self.T.reshape(self.e * self.d, self.h)
        self.Cb, _ = rref(U.T); self.dimC = len(self.Cb)
        self.Psi = nullspace(self.Cb)          # q x ed
        self.q = len(self.Psi)
        self.Y = vecs(self.d)

def planted(e, d, h, Np, seed):
    rng = np.random.default_rng(seed)
    T = np.zeros((e, d, h), np.uint8); prods = []
    Y = vecs(d)
    for n in range(Np):
        s = rng.integers(0, 2, e).astype(np.uint8)
        while not s.any(): s = rng.integers(0, 2, e).astype(np.uint8)
        while True:
            a, b = rng.integers(1, 2**d, 2)
            if a != b: break
        A1, A2 = rng.integers(0, 2, (2, h)).astype(np.uint8)
        T ^= (np.einsum('o,l,h->olh', s, Y[a], A2) ^ np.einsum('o,l,h->olh', s, Y[b], A1)).astype(np.uint8)
        prods.append((s, int(a), int(b)))
    return T, prods
def random_T(e, d, h, seed):
    return np.random.default_rng(seed).integers(0, 2, (e, d, h)).astype(np.uint8)

def piece(s, y): return np.kron(np.asarray(s, np.uint8), np.asarray(y, np.uint8))
def check(inst, prods):
    """True iff 2N pair vectors independent and C inside their span."""
    P = np.array([piece(s, inst.Y[y]) for s, a, b in prods for y in (a, b)])
    r = rank(P)
    return r == 2 * len(prods) and rank(np.vstack([P, inst.Cb])) == r

def check_cover(inst, prods):
    """valid decomposition (C inside span of pair vectors), dependence allowed. returns effective rank/2."""
    P = np.array([piece(s, inst.Y[y]) for s, a, b in prods for y in (a, b)])
    r = rank(P)
    return rank(np.vstack([P, inst.Cb])) == r

# ---------------- voting greedy (generic port of s5/greedy.py) ----------------
class State:
    def __init__(self, inst, rng):
        self.I = inst; self.rng = rng
        self.G = inst.Psi.copy(); self.prods = []; self.PB = np.zeros((0, inst.e * inst.d), np.uint8)
    @property
    def m(self): return len(self.G)
    def add_dir(self, dmask):
        rows = [i for i in range(self.m) if dmask >> i & 1]
        i = rows[0]; G = self.G.copy()
        for j in rows[1:]: G[j] ^= G[i]
        self.G = np.delete(G, i, 0)
    def img(self, s, y):
        e, d = self.I.e, self.I.d
        return (self.G.reshape(self.m, e, d) @ self.I.Y[y] & 1) @ s & 1
    def add_prod(self, s, a, b):
        Y = self.I.Y
        self.PB, _ = rref(np.vstack([self.PB, piece(s, Y[a]), piece(s, Y[b])]))
        self.prods.append((np.array(s, np.uint8), a, b))
        for y in (a, b):
            g = self.img(s, y); dm = int(sum(int(x) << i for i, x in enumerate(g)))
            if dm: self.add_dir(dm)
    def coverage(self):
        r1 = len(self.PB); r2 = rank(np.vstack([self.PB, self.I.Cb]))
        return r1 + self.I.dimC - r2
    def gain(self, cands):
        Y = self.I.Y; out = []; B = self.PB.copy(); r0 = len(B)
        for (s, a, b) in cands:
            M = np.vstack([B, piece(s, Y[a]), piece(s, Y[b])])
            if rank(M) == len(B) + 2: B, _ = rref(M); out.append((s, a, b))
        return out
    def candidates(self, maxk=10):
        e, d = self.I.e, self.I.d; Y = self.I.Y; m = self.m
        G3 = self.G.reshape(m, e, d).astype(np.int64)
        d0 = {}; votes = {}
        for y in range(1, 2**d):
            Gy = (G3 @ Y[y].astype(np.int64)) & 1
            K = nullspace(Gy)
            if len(K) == 0: continue
            K = K[:maxk]; k = len(K)
            idx = np.arange(1, 1 << k)
            S = ((((idx[:, None] >> np.arange(k)) & 1).astype(np.int64)) @ K) & 1
            H = np.einsum('mol,so->sml', G3, S) & 1
            D = (H @ Y[1:].T.astype(np.int64)) & 1           # ns x m x (2^d-1)
            Dk = (D * (1 << np.arange(m))[None, :, None]).sum(1)
            for si in range(len(S)):
                for yp in range(1, 2**d):
                    if yp == y: continue
                    pl = tuple(sorted((y, yp, y ^ yp)))
                    key = (S[si].tobytes(), pl)
                    dv = int(Dk[si, yp - 1])
                    tgt = d0 if dv == 0 else votes.setdefault(dv, {})
                    tgt[key] = (S[si].astype(np.uint8), pl[0], pl[1])
        return list(d0.values()), {k: list(v.values()) for k, v in votes.items()}
    def seed_random(self):
        e, d = self.I.e, self.I.d
        s = self.rng.integers(0, 2, e).astype(np.uint8)
        a, b = self.rng.choice(np.arange(1, 2**d), 2, replace=False)
        if s.any() and self.gain([(s, int(a), int(b))]): self.add_prod(s, int(a), int(b))

def greedy(inst, seed=0, maxN=None, topd=200):
    rng = np.random.default_rng(seed); st = State(inst, rng)
    maxN = maxN or inst.e * inst.d
    while st.coverage() < inst.dimC and len(st.prods) < maxN:
        d0, V = st.candidates()
        g0 = st.gain(d0)
        if g0:
            for p in g0:
                if st.gain([p]): st.add_prod(*p)
            continue
        ds = sorted(V, key=lambda k: -len(V[k]))[:topd]
        sc = {k: st.gain(V[k]) for k in ds}
        best = max(ds, key=lambda k: len(sc[k])) if ds else None
        if best is None or not sc[best]:
            st.seed_random(); continue
        st.add_dir(best)
        for p in sc[best]:
            if st.gain([p]): st.add_prod(*p)
    return st

# ---------------- Kipnis-Shamir-style W model -> CryptoMiniSat ----------------
def ks_model(inst, N, seed=0, fixed=(), lexs=True, cover=True, phi=True, tlimit=None, threads=1):
    """Variables: chart X (m x w) of Phi = R0 + X R1 (R = random basis of Psi), per product s (e), y1, y2 (d).
    Constraints: Phi_i (s (x) y) = 0 for y in {y1, y2}; s != 0, y1, y2, y1^y2 != 0.
    fixed: list of (s, a, b) products whose values are pinned (hybrid guessing).
    Returns (solver, decode)."""
    import pycryptosat
    e, d, q = inst.e, inst.d, inst.q; m = e * d - 2 * N; w = q - m
    rng = np.random.default_rng(seed)
    while True:
        Rm = rng.integers(0, 2, (q, q)).astype(np.uint8)
        if rank(Rm) == q: break
    R = (Rm.astype(np.int64) @ inst.Psi) & 1
    R0, R1 = R[:m], R[m:]
    S = pycryptosat.Solver(threads=threads, time_limit=tlimit) if tlimit else pycryptosat.Solver(threads=threads)
    nv = [0]
    def new(k=1):
        v = list(range(nv[0] + 1, nv[0] + 1 + k)); nv[0] += k; return v
    X = np.array(new(m * w)).reshape(m, w) if m * w else np.zeros((m, 0), int)
    def AND(a, b):
        z = new()[0]; S.add_clause([-z, a]); S.add_clause([-z, b]); S.add_clause([z, -a, -b]); return z
    def xor_eq(vs, rhs):
        vs = list(vs)
        if not vs:
            if rhs: S.add_clause([])   # unsat
            return
        S.add_xor_clause(vs, bool(rhs))
    prods = []
    for n in range(N):
        s = new(e); y1 = new(d); y2 = new(d)
        S.add_clause(s); S.add_clause(y1); S.add_clause(y2)
        dif = new(d)
        for i in range(d): xor_eq([dif[i], y1[i], y2[i]], 0)
        S.add_clause(dif)
        if n < len(fixed):
            fs, fa, fb = fixed[n]
            for i in range(e): S.add_clause([s[i] if fs[i] else -s[i]])
            for i in range(d):
                S.add_clause([y1[i] if inst.Y[fa][i] else -y1[i]]); S.add_clause([y2[i] if inst.Y[fb][i] else -y2[i]])
        for yv in ((y1, y2) if phi else ()):
            p = [AND(s[o], yv[l]) for o in range(e) for l in range(d)]      # pair vector entries (index o*d+l)
            u = []
            for j in range(w):
                uj = new()[0]; xor_eq([uj] + [p[t] for t in range(e * d) if R1[j, t]], 0); u.append(uj)
            for i in range(m):
                t_ij = [AND(int(X[i, j]), u[j]) for j in range(w)]
                xor_eq([p[t] for t in range(e * d) if R0[i, t]] + t_ij, 0)
        prods.append((s, y1, y2))
    if cover:   # exact: C inside span of pair vectors: Cb[c] = sum_n s_n (x) (z1 y1 + z2 y2)
        for c in range(inst.dimC):
            terms = [[] for _ in range(e * d)]
            for (s, y1, y2) in prods:
                z1, z2 = new(2)
                v = []
                for l in range(d):
                    vl = new()[0]; xor_eq([vl, AND(z1, y1[l]), AND(z2, y2[l])], 0); v.append(vl)
                for o in range(e):
                    for l in range(d): terms[o * d + l].append(AND(s[o], v[l]))
            for t in range(e * d): xor_eq(terms[t], int(inst.Cb[c, t]))
    # symmetry breaking: s of free products lexicographically ordered is costly; use first-bit ordering only
    def decode(sol):
        out = []
        for s, y1, y2 in prods:
            sv = np.array([sol[v] for v in s], np.uint8)
            a = int(sum(int(sol[v]) << i for i, v in enumerate(y1))); b = int(sum(int(sol[v]) << i for i, v in enumerate(y2)))
            out.append((sv, a, b))
        return out
    return S, decode, nv[0]



import subprocess, sys, json, time, multiprocessing as mp
try:
    import pycryptosat
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pycryptosat'], check=False)
JOBS = [{'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'random', 'seed': 0}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'random', 'seed': 1}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'random', 'seed': 2}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'random', 'seed': 3}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'random', 'seed': 4}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'random', 'seed': 5}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'random', 'seed': 6}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'random', 'seed': 7}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'random', 'seed': 8}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'random', 'seed': 9}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'random', 'seed': 0}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'random', 'seed': 1}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'random', 'seed': 2}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'random', 'seed': 3}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'random', 'seed': 4}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'random', 'seed': 5}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'random', 'seed': 6}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'random', 'seed': 7}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'random', 'seed': 8}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'random', 'seed': 9}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'random', 'seed': 0}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'random', 'seed': 1}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'random', 'seed': 2}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'random', 'seed': 3}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'random', 'seed': 4}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'random', 'seed': 5}, {'kind': 'greedy', 'dims': (16, 5, 52), 'T': 'random', 'seed': 0}, {'kind': 'greedy', 'dims': (16, 5, 52), 'T': 'random', 'seed': 1}, {'kind': 'greedy', 'dims': (16, 5, 52), 'T': 'random', 'seed': 2}, {'kind': 'greedy', 'dims': (16, 5, 52), 'T': 'random', 'seed': 3}, {'kind': 'greedy', 'dims': (20, 6, 90), 'T': 'random', 'seed': 0}, {'kind': 'greedy', 'dims': (20, 6, 90), 'T': 'random', 'seed': 1}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'planted', 'Np': 11, 'seed': 0}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'planted', 'Np': 11, 'seed': 1}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'planted', 'Np': 11, 'seed': 2}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'planted', 'Np': 11, 'seed': 3}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'planted', 'Np': 11, 'seed': 4}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'planted', 'Np': 12, 'seed': 0}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'planted', 'Np': 12, 'seed': 1}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'planted', 'Np': 12, 'seed': 2}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'planted', 'Np': 12, 'seed': 3}, {'kind': 'greedy', 'dims': (8, 4, 20), 'T': 'planted', 'Np': 12, 'seed': 4}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'planted', 'Np': 14, 'seed': 0}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'planted', 'Np': 14, 'seed': 1}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'planted', 'Np': 14, 'seed': 2}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'planted', 'Np': 14, 'seed': 3}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'planted', 'Np': 15, 'seed': 0}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'planted', 'Np': 15, 'seed': 1}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'planted', 'Np': 15, 'seed': 2}, {'kind': 'greedy', 'dims': (10, 4, 24), 'T': 'planted', 'Np': 15, 'seed': 3}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'planted', 'Np': 23, 'seed': 0}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'planted', 'Np': 23, 'seed': 1}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'planted', 'Np': 23, 'seed': 2}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'planted', 'Np': 24, 'seed': 0}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'planted', 'Np': 24, 'seed': 1}, {'kind': 'greedy', 'dims': (12, 5, 40), 'T': 'planted', 'Np': 24, 'seed': 2}, {'kind': 'greedy', 'dims': (16, 5, 52), 'T': 'planted', 'Np': 32, 'seed': 0}, {'kind': 'greedy', 'dims': (16, 5, 52), 'T': 'planted', 'Np': 32, 'seed': 1}, {'kind': 'greedy', 'dims': (16, 5, 52), 'T': 'planted', 'Np': 33, 'seed': 0}, {'kind': 'greedy', 'dims': (16, 5, 52), 'T': 'planted', 'Np': 33, 'seed': 1}]
def make(j):
    e, d, h = j['dims']
    if j['T'] == 'random': return Inst(random_T(e, d, h, j['seed'])), None
    T, pr = planted(e, d, h, j['Np'], j['seed']); return Inst(T), pr
def job(ji):
    j = JOBS[ji]; t = time.time(); I, pr = make(j); r = dict(j, i=ji, dimC=I.dimC)
    try:
        if j['kind'] == 'greedy':
            st = greedy(I, j.get('gseed', j['seed'])); r.update(N=len(st.prods), ok=bool(check(I, st.prods)))
        else:
            S, dec, nv = ks_model(I, j['N'], seed=j.get('chart', 0), phi=j.get('phi', True), tlimit=j['tlimit'],
                                  cover=j.get('cover', True))
            res, sol = S.solve()
            r.update(vars=nv, res=res)
            if res:
                P = dec(sol); r.update(valid=bool(check_cover(I, P)), indep=bool(check(I, P)))
    except Exception as ex:
        r['err'] = repr(ex)
    r['sec'] = round(time.time() - t, 1)
    with open('/kaggle/working/res.jsonl', 'a') as f: f.write(json.dumps(r, default=str) + '\n')
    return r
if __name__ == '__main__':
    import pycryptosat
    with mp.Pool(4) as p:
        for r in p.imap_unordered(job, range(len(JOBS))): print(json.dumps(r, default=str), flush=True)
