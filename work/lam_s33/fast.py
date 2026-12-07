"""Fast model: e2^2 via 1143-dim Gram algebra (K=(UU^T)^2), ~100x cheaper than P x P form.
e2^2 = ||Y||^2 - 2 sum_r tr(w_r^T N_r w_r) + ||M||^2,  Y = Wb^T K Wb (414x414), Wb=blockdiag(w_r).
Accuracy ~1e-10 relative on e2^2 (cancellation); final checks must use model.Model / official."""
import os, math, numpy as np, torch
torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'fast_cache.npz')
G_FLOOR = 3.914898


def build():
    import model as MM
    m = MM.Model(MM.SRC)
    R, B, C = m.R, m.B, m.C
    U = m.U2.reshape(R * B, MM.N)
    K = (U @ U.T) ** 2
    A = m.A.numpy().reshape(R * B, MM.P)
    Mn = m.M.numpy()
    AM = A @ Mn
    Nr = np.stack([AM[r * B:(r + 1) * B] @ A[r * B:(r + 1) * B].T for r in range(R)])
    np.savez(CACHE, U=U, K=K, Nr=Nr, M2=(Mn * Mn).sum(), H0=m.H0, V1=m.V1, pair=m.pair, w0=m.w0, W0=m.W0,
             consts=np.array([m.ecore, m.eta, m.beta, m.Eu]), Kerr=np.abs(K - A @ A.T).max())
    print('built; K check', np.abs(K - A @ A.T).max())


class Fast:
    def __init__(self, dev='cpu'):
        if not os.path.exists(CACHE):
            build()
        z = np.load(CACHE)
        self.w0 = z['w0']; self.W0 = z['W0']
        self.R, self.B, self.C = self.w0.shape
        t = lambda a: torch.tensor(a, device=dev)
        R, B = self.R, self.B
        self.U = t(z['U']).reshape(R, B, -1)
        self.Kc = t(z['K'].reshape(R * B, R, B).transpose(1, 0, 2).copy())      # (R, RB, B): columns of group s
        self.Nr = t(z['Nr']); self.M2 = float(z['M2'])
        self.H0 = t(z['H0']); self.V1 = t(z['V1']); self.pair = torch.as_tensor(z['pair'], device=dev)
        self.ecore, self.eta, self.beta, self.Eu = [float(v) for v in z['consts']]

    def e2sq(self, w):
        R, B, C = w.shape
        KW = torch.bmm(self.Kc, w).permute(1, 0, 2).reshape(R, B, R * C)
        Y = torch.bmm(w.transpose(1, 2), KW)
        return (Y * Y).sum() - 2 * (torch.bmm(self.Nr, w) * w).sum() + self.M2

    def parts(self, w, W, wabs=None, babs=None):
        """w (R,B,C), W (R,C). Returns dict e1sq,e2sq,Lam,gap,leff."""
        if wabs is None: wabs = w.abs()
        a = torch.bmm(w, W.unsqueeze(2)).reshape(-1)
        Uf = self.U.reshape(a.shape[0], -1)
        h = self.H0 - (Uf.T * a) @ Uf
        h = 0.5 * (h + h.T)
        ev, phi = torch.linalg.eigh(h)
        Q = (self.V1.T * ev[self.pair]) @ self.V1
        e1sq = ((Q - h) ** 2).sum()
        e2sq = self.e2sq(w)
        if babs is None: babs = (W + w.sum(1)).abs()
        Lam = ev.abs().sum() + 0.25 * ((wabs.sum(1) + babs) ** 2).sum()
        gap = self.Eu - (self.ecore - self.eta * self.beta - (ev.abs().sum() - ev.sum()) - 0.5 * (W ** 2).sum())
        leff = torch.sqrt(gap * (2 * Lam - gap))
        return dict(e1sq=e1sq, e2sq=e2sq, Lam=Lam, gap=gap, leff=leff, ev=ev)


if __name__ == '__main__':
    import time
    f = Fast()
    w = torch.tensor(f.w0, requires_grad=True); W = torch.tensor(f.W0, requires_grad=True)
    for i in range(3):
        t = time.time(); r = f.parts(w, W); (r['leff'] + r['e1sq'] + r['e2sq']).backward(); print('t', time.time() - t)
    print({k: (v.item() if v.numel() == 1 else None) for k, v in r.items()}, 'e1', math.sqrt(r['e1sq']), 'e2', math.sqrt(r['e2sq']), 'M2', f.M2)
