"""Recentred high-precision Gram model: e2^2(w) = e2^2(wref) + lin(E) + quad terms, E = w - wref (no cancellation near wref)."""
import os, math, numpy as np, torch
from fast import Fast, G_FLOOR, CACHE
torch.set_default_dtype(torch.float64)


class Fast2(Fast):
    def __init__(self, wref=None, e2ref_sq=None, dev='cpu'):
        super().__init__(dev)
        z = np.load(CACHE)
        R, B, C = self.R, self.B, self.C
        self.Kfull = torch.tensor(z['K'], device=dev)
        self.set_ref(self.w0 if wref is None else wref, e2ref_sq)

    def set_ref(self, wref, e2ref_sq=None):
        R, B, C = self.R, self.B, self.C
        self.wr = torch.tensor(wref, device=self.Kc.device)
        self.KWr = torch.bmm(self.Kc, self.wr).permute(1, 0, 2).reshape(R, B, R * C)     # (R,B,RC): rows group r, cols (s,c)
        self.Sww = torch.bmm(self.wr.transpose(1, 2), self.KWr)                          # (R,C,RC)
        # N0' w0 per group: (Nr - (K D0 K)_rr) wr ;  (K D0 K)_rr wr = KWr[r] @ Sww[:, :, r-block]^T ... compute directly
        KD = torch.bmm(self.KWr, self.Sww.transpose(1, 2))    # (R,B,C): sum_{s,c'} KWr[r,b,(s,c')] Sww[r,c,(s,c')] = (K D0 K)_rr wr
        self.G0w = torch.bmm(self.Nr, self.wr) - KD            # N0'_r wr
        if e2ref_sq is None:
            e2ref_sq = float(((self.Sww ** 2).sum() - 2 * (torch.bmm(self.Nr, self.wr) * self.wr).sum() + self.M2))
        self.e2ref_sq = e2ref_sq

    def e2sq(self, w):
        R, B, C = w.shape
        E = w - self.wr
        KE = torch.bmm(self.Kc, E).permute(1, 0, 2).reshape(R, B, R * C)
        SEw = torch.bmm(E.transpose(1, 2), self.KWr)      # E^T K w0  (R,C,RC)
        SwE = torch.bmm(self.wr.transpose(1, 2), KE)      # w0^T K E
        SEE = torch.bmm(E.transpose(1, 2), KE)
        # Delta = E w0^T + w0 E^T + E E^T ; Y := "w^T K w - w0^T K w0" = SEw + SwE + SEE ; tr(DKDK)-type identity:
        # ||Sww + T||^2 - ||Sww||^2 - 2<N,..> handled as: e2^2 = e2ref^2 + 2<Sww,T> - 2 lin_N + ||T||^2 with T = SEw+SwE+SEE
        T = SEw + SwE + SEE
        # 2<Sww,T> - 2 tr(Delta N) = -4 <E, G0w> + [2<Sww,SEE> - 2<E, N E>]
        lin = -4 * (E * self.G0w).sum()
        q = 2 * (self.Sww * SEE).sum() - 2 * (torch.bmm(self.Nr, E) * E).sum()
        return self.e2ref_sq + lin + q + (T * T).sum()


if __name__ == '__main__':
    import model as MM
    m = MM.Model(MM.SRC)
    F2 = Fast2(e2ref_sq=m.metrics_t(torch.tensor(m.w0), torch.tensor(m.W0))['e2sq'].item())
    rng = np.random.default_rng(0)
    for s in (0, 1e-6, 1e-4, 1e-2):
        w = m.w0 + s * rng.standard_normal(m.w0.shape)
        ex = m.metrics_t(torch.tensor(w), torch.tensor(m.W0))['e2sq'].item()
        a = F2.e2sq(torch.tensor(w)).item(); b = Fast.e2sq(F2, torch.tensor(w)).item() if hasattr(Fast, 'e2sq') else float('nan')
        print(s, 'exact', ex, 'fast2 err', a - ex, 'rel', (a - ex) / ex)
