import numpy as np, torch, gptq
import rlib, wordpolish as WP
torch.set_num_threads(6)
ctx=rlib.Ctx(need_ref=False)
z=np.load('runs/dtrim142/two_body_prepolish.npz'); words=z['words2'].astype(np.int64); w=z['w']
st=WP.State(ctx,words,w); print('start', st.err()*1e3)
H=gptq.row_hessians(words/128.0,w,ctx.edges); hd=np.diagonal(H,axis1=1,axis2=2)
rs,cs=np.nonzero(hd>=np.quantile(hd,0.85)); mv=WP.gen_moves(words,(rs,cs))
dE=np.empty(len(mv))
for i0 in range(0,len(mv),1500):
    sl=mv[i0:i0+1500]; nw=WP.apply_moves(words,sl)[sl[:,0]] if False else None
    nw=words[sl[:,0]].copy(); ar=np.arange(len(sl))
    nw[ar,sl[:,1]]=(nw[ar,sl[:,1]]+sl[:,2])%256
    p=sl[:,3]>=0; idx=np.nonzero(p)[0]; nw[idx,sl[idx,3]]=(nw[idx,sl[idx,3]]+sl[idx,4])%256
    dE[i0:i0+1500]=st.price(sl[:,0],nw)
o=np.argsort(dE); print('n moves',len(mv),'n improving',(dE<0).sum(),'top preds',dE[o[:5]])
for i in o[:5]:
    s2=WP.State(ctx,WP.apply_moves(words,mv[[i]]),w); print(mv[i],'pred',dE[i],'actual',s2.E2-st.E2)
