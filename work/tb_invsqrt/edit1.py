import sim, sys
from fractions import Fraction
h,ops=sim.parse('base.kmx')
assert ops[9440][0]=='Z_POW' and ops[9440][1]==(6,)
assert sim.op_text(ops[9442])=='CCX q23 q35 q21' and sim.op_text(ops[9444])=='Z_POW q21 0.25' and sim.op_text(ops[9446])=='Z_POW q6 1.75'
assert sim.op_text(ops[9448])=='HMR q21 b670' and sim.op_text(ops[9450])=='CZ q23 q35 if b670'
for i in range(9441,9452): print('del',i,sim.op_text(ops[i]))
new=[]
for i,op in enumerate(ops):
    if i==120: new.append(['Z_POW',(32,),None,None,Fraction(1,2)])
    if i==145:
        new += [['CX',(33,24),None,None,None],['Z_POW',(24,),None,None,Fraction(3,2)],['CX',(33,24),None,None,None]]
    if 9441<=i<=9451: continue
    if i==9440:
        op=list(op); op[4]=op[4]-Fraction(1,4); print('new angle', sim.ang_dec(op[4]))
    new.append(op)
sim.write_kmx('e1.kmx',h,new)
