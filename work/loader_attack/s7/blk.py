import sys; sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7')
from dec7 import *
OUT25 = [o for o in range(30) if o % 6]           # bits 1..5 of each slot
def mixed(D, cols):
    """D: 30 x NV -> T: 25 x 76 x 13 (banks 0..75 normalized against bank 0, normal cols minus l0)"""
    norm = [l for l in range(16) if l not in cols]; l0 = norm[0]; nl = norm[1:]
    X = np.zeros((25, 77, 16), np.uint8)
    X[:, BANK, LOW] = D[OUT25]
    T = X[:, :76, :][:, :, nl] ^ X[:, :76, l0][:, :, None] ^ X[:, 0:1, nl] ^ X[:, 0:1, l0][:, :, None]
    return T, norm
def qvec(q, norm): return (q[norm[1:]] ^ q[norm[0]]).astype(np.uint8)
def setup(k, W=None, P=None):
    L = gp_desc(); P = P or L[k]; W = words() if W is None else W
    D = Dk(W, k); T, norm = mixed(D, P['cols']); d = decode(P)
    M = P['M'].astype(np.uint8)[:, OUT25]
    Q1 = np.array([qvec(x[0], norm) for x in d]); Q2 = np.array([qvec(x[2], norm) for x in d])
    A1 = np.array([x[1][:76] ^ x[1][0] for x in d]) & 1; A2 = np.array([x[3][:76] ^ x[3][0] for x in d]) & 1
    return dict(P=P, D=D, T=T, norm=norm, M=M, Q1=Q1, Q2=Q2, A1=A1.astype(np.uint8), A2=A2.astype(np.uint8))
def check_model(S):
    T, M, Q1, Q2, A1, A2 = S['T'], S['M'], S['Q1'], S['Q2'], S['A1'], S['A2']
    # sum_n m_n (x) (A1_n(h) q2_n + A2_n(h) q1_n)
    R = np.zeros_like(T)
    for n in range(len(M)):
        R ^= (M[n][:, None, None] & (A1[n][None, :, None] & Q2[n][None, None, :] ^ A2[n][None, :, None] & Q1[n][None, None, :]))
    return (R ^ T).sum()
if __name__ == '__main__':
    k = int(sys.argv[1]); S = setup(k); print('model residual', check_model(S))
