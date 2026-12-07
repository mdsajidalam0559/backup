"""Build edit E368: remove the phase fix-up of HMR q368@46912466 (ops 46912467..46912472: CX,CX,CCZ_IF,CX,CX,CZ_IF).
Exactness: exact-ANF pass (tb_dqi/sim/anf3.cpp, tony/anf3.iv) shows q368's form is identically 0 right before the HMR,
so the measured value is 0 on every input and the fix-up phase (-1)^(m*v) is the identity."""
import sys
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/tb_dqi')
import dump, kmb, kmbpatch
src = '/home/sajid/Work/google_quantum_ai/work/v6/stage/dqi.kmb'; dst = sys.argv[1]
k = kmb.read(src)
old = [dump.fmt(*r) for r in dump.gen(k, 46912465, 46912474)]
print('\n'.join(old))
exp = ['CX q95 q368', 'HMR q368 b49140', 'CX q856 q507', 'CX q896 q507', 'CCZ q63 q507 q204 if b49140', 'CX q896 q507', 'CX q856 q507', 'CZ q63 q204 if b49140', 'BIT_STORE0 b49140']
assert [l.split(None, 1)[1].strip() for l in old] == exp
kmbpatch.patch(src, dst, [(46912467, 46912473, [])])
k2 = kmb.read(dst)
print('new:'); print('\n'.join(dump.fmt(*r) for r in dump.gen(k2, 46912465, 46912468)))
print('ops', len(k.ops), '->', len(k2.ops), 'toffolis', int(k.is_toffoli.sum()), '->', int(k2.is_toffoli.sum()))
