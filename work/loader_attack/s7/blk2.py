import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from blk import *
def lin_span_contains(B, v):
    return rank(np.vstack([B, v[None]])) == rank(B)
def blocks(S):
    T, M = S['T'], S['M']; nP = len(M)
    T1 = T.reshape(25, -1)
    rel = nullspace(T1.T)                      # functionals phi with phi.T = 0
    e = nP - 2
    sr = [rank(M[n:e]) for n in range(e + 1)]
    # block 3 start: smallest n with rank(M[n:e]) <= 9 ; block 2 start: smallest n with rank <= 17
    n3 = min(n for n in range(e + 1) if sr[n] <= 9); n2 = min(n for n in range(e + 1) if sr[n] <= 17)
    S3 = rref(M[n3:e])[0]; S23 = rref(M[n2:e])[0]
    cls = []
    for n in range(nP):
        if n >= e: cls.append(0)
        elif lin_span_contains(S3, M[n]): cls.append(3)
        elif lin_span_contains(S23, M[n]): cls.append(2)
        else: cls.append(1)
    return dict(rel=rel, n2=n2, n3=n3, S3=S3, S23=S23, cls=np.array(cls))
if __name__ == '__main__':
    for k in map(int, sys.argv[1:]):
        S = setup(k); B = blocks(S); c = B['cls']
        print(k, 'rel', B['rel'].shape[0], 'dims S23', len(B['S23']), 'S3', len(B['S3']), 'n2', B['n2'], 'n3', B['n3'],
              'counts', [(c == i).sum() for i in (1, 2, 3, 0)], 'rel in S3?', lin_span_contains(B['S3'], B['rel'][0]) if len(B['rel']) else None)
        print('   order', ''.join(str(x) for x in c))
