"""Differentiable (torch float64) model of the dfthcsos metrics at fixed angle words, in (w, Woff)."""
import sys, math, numpy as np, torch
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
from dfthcsos import verify as V
from dfthcsos.scoreinfra import dfthc_math as DM
from scipy.optimize import linear_sum_assignment
torch.set_default_dtype(torch.float64)
SRC = __import__('os').environ.get('CHEM_SRC','/home/sajid/Work/google_quantum_ai/work/v15/stage/dfthcsos/submission.npz')
N = 76
IU = np.triu_indices(N); P = len(IU[0])
SQ2 = np.where(IU[0] == IU[1], 1.0, math.sqrt(2.0))


class Model:
    def __init__(self, src=SRC):
        import os
        z = np.load(src)
        self.z = {k: np.array(z[k]) for k in z.files}
        if os.environ.get('WORDS'):
            nw = np.load(os.environ['WORDS'])
            assert nw.shape == self.z['angle_words'].shape
            self.z['angle_words'] = nw.astype(self.z['angle_words'].dtype)
        inp = V.load_inputs(src)
        self.inp = inp
        self.w0 = inp.w.copy(); self.W0 = inp.W.copy()
        R, B, C = self.w0.shape; self.R, self.B, self.C = R, B, C
        words = self.z['angle_words']; edges = self.z['tree_edges']
        u = DM.reconstruct_u_vectors(words / (1 << 6), edges)
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        self.V1 = u[:N]
        U2 = u[N:].reshape(R, B, N)
        U2 = U2 / np.linalg.norm(U2, ord=2, axis=2)[:, :, None]
        self.U2 = U2
        ref = inp.ref; S = inp.S
        self.eta = ref['electrons']; self.beta = inp.beta_1; self.ecore = ref['ecore']; self.Eu = inp.energy_upper
        h1_thc = ref['oei'] - 0.5 * np.einsum('prrq->pq', ref['tei'])
        self.H0 = h1_thc - 0.5 * self.eta * S + self.beta * np.eye(N)
        # packed target M = tei + (S x I + I x S)/2
        tei = ref['tei']
        T = tei[IU[0], IU[1]][:, IU[0], IU[1]]           # (P,P)
        dg = (IU[0] == IU[1]).astype(float)
        Sp = S[IU[0], IU[1]]
        T = T + 0.5 * (Sp[:, None] * dg[None, :] + dg[:, None] * Sp[None, :])
        self.M = torch.tensor(T * SQ2[:, None] * SQ2[None, :])
        A = U2[:, :, IU[0]] * U2[:, :, IU[1]] * SQ2       # (R,B,P)
        self.A = torch.tensor(A)
        self.U2t = torch.tensor(U2)
        self.H0t = torch.tensor(self.H0)
        self.V1t = torch.tensor(self.V1)
        # fixed pairing from the start point
        self.pair = self.pairing(self.w0, self.W0)

    def h1p_np(self, w, W):
        X = DM.reconstruct_x(self.U2, w)
        X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
        return DM.build_h1_prime(self.H0 + 0.5 * self.eta * self.inp.S - self.beta * np.eye(N) * 0, self.inp.S * 0, 0.0, self.eta, W, X) if False else \
            self.H0 - np.einsum('rc,rcpq->pq', W, X)

    def pairing(self, w, W):
        ev, phi = np.linalg.eigh(self.h1p_np(w, W))
        ov = np.abs(self.V1 @ phi)
        qi, ii = linear_sum_assignment(-ov)
        perm = np.empty(N, dtype=np.int64); perm[qi] = ii   # row j gets eigen index perm[j]
        return perm

    def metrics_t(self, w, W, wabs=None):
        """w (R,B,C), W (R,C) torch tensors. wabs: tensor used for sum_b |w| (default |w|)."""
        if wabs is None:
            wabs = w.abs()
        a = torch.einsum('rc,rbc->rb', W, w)
        h = self.H0t - torch.einsum('rb,rbp,rbq->pq', a, self.U2t, self.U2t)
        h = 0.5 * (h + h.T)
        ev, phi = torch.linalg.eigh(h)
        lam_rows = ev[torch.as_tensor(self.pair)]
        Q = (self.V1t.T * lam_rows) @ self.V1t
        e1sq = ((Q - h) ** 2).sum()
        F = torch.einsum('rbp,rbc->prc', self.A, w).reshape(P, -1)
        Rk = F @ F.T - self.M
        e2sq = (Rk * Rk).sum()
        sw = w.sum(1)
        Lam = ev.abs().sum() + 0.25 * ((wabs.sum(1) + (W + sw).abs()) ** 2).sum()
        Esos = self.ecore - self.eta * self.beta - (ev.abs().sum() - ev.sum()) - 0.5 * (W ** 2).sum()
        gap = self.Eu - Esos
        leff = torch.sqrt(gap * (2 * Lam - gap))
        return dict(e1sq=e1sq, e2sq=e2sq, Lam=Lam, gap=gap, leff=leff, ev=ev, phi=phi)

    def metrics_np(self, w, W):
        with torch.no_grad():
            m = self.metrics_t(torch.tensor(w), torch.tensor(W))
        return dict(error_1=math.sqrt(m['e1sq'].item()), error_2=math.sqrt(max(m['e2sq'].item(), 0)),
                    Lambda=m['Lam'].item(), E_gap=m['gap'].item(), lambda_eff=m['leff'].item())

    def official(self, w, W):
        return DM.evaluate_dfthc_angle_words(self.z['angle_words'], w, W, self.inp.S, self.beta, self.inp.ref,
                                             brot=7, tree_edges=self.z['tree_edges'], energy_upper=self.Eu)
