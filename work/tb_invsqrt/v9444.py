import sim, numpy as np
from analyze import span_test, gather, solve
h,ops=sim.parse('base.kmx')
for mode,seed in [('rand',1),('zero',0),('one',0),('rand',5)]:
    s=sim.Sim(39,mode,seed); snap={}
    for i,op in enumerate(ops):
        if i in (118,120,125,128,131,133,9440,9442,9443): snap[i]=s.S.copy()
        s.step(op)
    v=snap[9443][21]  # after CCX at 9442
    q6=snap[9440][6]
    print(mode, 'v support x=', (np.flatnonzero(sim.unpack(v))+1)[:40], sim.popcount(v))
    for t in (118,120,125,128,131,133):
        print('  t',t,'q32==v', not ((snap[t][32]^v)&sim.PADMASK).any(), 'q32 pop', sim.popcount(snap[t][32]))
    # q6@9440 on v-lanes as affine of wires at time 120..131
    idx=np.flatnonzero(sim.unpack(v))
    for t in (120,125,128,131):
        r=span_test(snap[t], v, q6, set(), idx)
        print('  q6@9440 on v-lanes affine at',t,':',r)
    print('  q6 on v lanes', sim.unpack(q6)[idx])
