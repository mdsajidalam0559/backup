import numpy as np, torch
import rlib, wordpolish as WP
from trim_discrete import removal_prices
from rlib import N
torch.set_num_threads(6)
ctx=rlib.Ctx(need_ref=False)
words=ctx.public_words[N:].copy(); w=ctx.public_w.copy()
st=WP.State(ctx,words,w); print('start', st.err()*1e3)
rs,cs=np.array([5,100,700,900]),np.array([72,40,10,60])
mv=WP.gen_moves(words,(rs,cs)); print(len(mv),'moves')
sel=mv[:6]
for m in sel:
    nw=WP.apply_moves(words,m[None])
    p=st.price(np.array([m[0]]), nw[[m[0]]])[0]
    s2=WP.State(ctx,nw,w); print(m, 'pred', p, 'actual', s2.E2-st.E2)
pr=removal_prices(st)
i=37; w2=w.copy(); w2.reshape(-1,44)[i]=0; s3=WP.State(ctx,words,w2); print('removal pred',pr[i],'actual',s3.E2-st.E2)
print('codes after a move ok:', rlib.check_codes(np.vstack([ctx.public_words[:N], WP.apply_moves(words, mv)]))['ok'] if False else '')
