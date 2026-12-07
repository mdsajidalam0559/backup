"""Special-column analysis/solver data (Session 7).  Per product: m (30), alpha/beta (77, value at l0),
q1/q2 (16, bank-0 relative so q(l0)=0), sigma1/sigma2 on special columns (77 banks)."""
import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from lib7 import *
def tt2grid(x):
    X = np.full((77, 16), -1, np.int8); X[BANK, LOW] = x; return X
def extract(P, W, k):
    F, U, V = ops_of(P); cols = P['cols']; norm = [l for l in range(16) if l not in cols]; l0 = norm[0]
    nP = len(U); D = Dk(W, k)
    prods = []
    for n in range(nP):
        d = {}
        for name, x in (('u', U[n]), ('v', V[n])):
            X = tt2grid(x).astype(np.int16); a = X[:, l0].copy()
            q = (X[0] ^ a[0]) & 1                          # q(l) = u(0,l) - u(0,l0)
            sig = {rho: np.where(X[:, rho] >= 0, (X[:, rho] ^ a) & 1, -1) for rho in cols}
            # check normal columns: X[h,l] = a[h] + q[l]
            ok = all((X[h, l] < 0) or (X[h, l] == (a[h] ^ q[l])) for h in range(77) for l in norm)
            d[name] = dict(a=a & 1, q=q.astype(np.uint8), sig=sig, ok=ok)
        qn1 = d['u']['q'][norm].any(); qn2 = d['v']['q'][norm].any()
        kind = 'reg' if (qn1 and qn2) else ('half' if (qn1 or qn2) else 'tail')
        prods.append(dict(m=P['M'][n].astype(np.uint8), u=d['u'], v=d['v'], kind=kind))
    return dict(prods=prods, cols=cols, norm=norm, l0=l0, D=D, F=F, P=P)
def delta(E, rho):
    """Delta_o(h) = D_o(h,rho) - D_o(h,l0) for h with column rho present (30 x 77, -1 if absent)"""
    D = E['D']; X = np.full((30, 77, 16), -1, np.int16); X[:, BANK, LOW] = D
    out = np.where(X[:, :, rho] >= 0, (X[:, :, rho] ^ X[:, :, E['l0']]) & 1, -1)
    return out
def check_identity(E):
    """Delta_o(h) = sum_n m_on [a_n s2_n + b_n s1_n + s1 s2] + (R part) ; return residual pattern (should be const_o + r_o . B(h))"""
    res = {}
    for rho in E['cols']:
        Dl = delta(E, rho); acc = np.zeros((30, 77), np.int64)
        for p in E['prods']:
            a, b = p['u']['a'], p['v']['a']; s1, s2 = p['u']['sig'][rho], p['v']['sig'][rho]
            val = (a & s2) ^ (b & s1) ^ (s1 & s2)
            acc ^= np.outer(p['m'], np.where(s1 >= 0, val, 0))
        r = np.where(Dl >= 0, (Dl ^ acc) & 1, -1)
        res[rho] = r
    return res
if __name__ == '__main__':
    k = int(sys.argv[1]); L = gp_desc(); E = extract(L[k], words(), k)
    from collections import Counter
    print('kinds', Counter(p['kind'] for p in E['prods']), 'all normal-col splits ok', all(p['u']['ok'] and p['v']['ok'] for p in E['prods']))
    res = check_identity(E); P = L[k]; nm = len(P['B'])
    for ci, rho in enumerate(E['cols']):
        r = res[rho]; rows = range(0, nm - 4) if ci == 0 else range(nm - 4, nm)
        Bm = P['B'][list(rows)].astype(np.uint8)      # 4 x 77
        # residual should be in span(1, B_j) per output -> check
        basis = np.vstack([np.ones(77, np.uint8), Bm])[:, :76]
        from_sp = []
        import importlib
        sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver'); from gf import rank
        bad = 0
        for o in range(30):
            if o % 6 == 0: continue
            v = r[o, :76].astype(np.uint8)
            if rank(np.vstack([basis, v])) > rank(basis): bad += 1
        print(f'col {rho}: outputs whose residual is NOT in span(1,B): {bad}')
