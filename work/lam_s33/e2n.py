import sys, numpy as np, torch, math
from fast import Fast
from ncg import newton_cg
torch.set_num_threads(4)
FM = Fast(); R, B, C = FM.R, FM.B, FM.C
src = sys.argv[1]; tag = sys.argv[2]
w = FM.w0 if src == '-' else np.load(src)
def KWY(w):
    KW = torch.bmm(FM.Kc, w).permute(1, 0, 2).reshape(R, B, R * C); Y = torch.bmm(w.transpose(1, 2), KW)
    return (Y * Y).sum() - 2 * (torch.bmm(FM.Nr, w) * w).sum() + FM.M2
fun = lambda x: 1e4 * KWY(x.reshape(R, B, C))
x = newton_cg(fun, torch.tensor(w.ravel()), iters=int(sys.argv[3]), cg_max=int(sys.argv[4]), tag=tag,
              report=lambda x: f'e2={math.sqrt(max(fun(x).item(),0) / 1e4) * 1e3:.6f}mHa', seconds=float(sys.argv[5]))
np.save(f'runs/e2n_{tag}.npy', x.numpy().reshape(R, B, C))
