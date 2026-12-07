import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from zan import *
def reduced(k, b, S=None, B=None, res=None):
    if S is None: S, B, res = spaces(k)
    r = res[b]; Phi = r['Phi']; no = len(Phi); V = rref(r['pv'])[0]; Vm = V.reshape(len(V), no, 13)
    # co-outputs psi with psi(x)anything in Z  <=> psi.c = 0 for all products: psi in ann of {c}
    cs = np.array([Phi @ S['M'][n] & 1 for n in r['mine']])
    keep_out = rref(cs)[0]                      # basis of the span of c's (rows) -> new output coords
    # low functionals x with F^o (x) x in Z  <=> V's low parts all in ker x
    qs = Vm.transpose(0, 1, 2).reshape(-1, 13)
    keep_low = rref(qs)[0]                       # span of low parts
    # express V in coords: c in span(keep_out) basis, q in span(keep_low) basis
    def coords(Bm, v):     # solve v = sum a_i Bm_i
        A = np.vstack([Bm, v]).T
        sol = nullspace(A)
        s = [x for x in sol if x[-1]]
        return s[0][:-1]
    pv2 = []
    for n in r['mine']:
        c = coords(keep_out, Phi @ S['M'][n] & 1)
        for q in (S['Q1'][n], S['Q2'][n]):
            if q.any(): pv2.append(np.kron(c, coords(keep_low, q)) & 1)
    pv2 = np.array(pv2, np.uint8); oo, ll = len(keep_out), len(keep_low)
    V2 = rref(pv2)[0]; Z2 = nullspace(V2)
    return dict(o=oo, l=ll, V=V2, Z=Z2, keep_out=keep_out, keep_low=keep_low, pv=pv2)
def rk_elem(z, o, l): return rank(z.reshape(o, l))
if __name__ == '__main__':
    k = int(sys.argv[1]); S, B, res = spaces(k)
    for b in (1, 2, 3):
        R = reduced(k, b, S, B, res); o, l, Z = R['o'], R['l'], R['Z']
        print(f'k{k} block{b}: eff outputs {o}, low dims {l}, dimV {len(R["V"])}, dimZ {len(Z)}  (pairs {len(R["pv"])})')
        if len(Z) <= 14:
            from collections import Counter
            cnt = Counter()
            low = []
            for i in range(1, 2 ** len(Z)):
                z = np.zeros(o * l, np.uint8)
                for t in range(len(Z)):
                    if (i >> t) & 1: z ^= Z[t]
                rr = rk_elem(z, o, l); cnt[rr] += 1
                if rr <= 2: low.append(z.reshape(o, l))
            print('   rank distribution', sorted(cnt.items()))
            for z in low[:12]:
                print('   low-rank elem: rows', [''.join(map(str, row)) for row in z if row.any()], ' row-space dim', rank(z), ' outputs used', ''.join(str(int(row.any())) for row in z))
