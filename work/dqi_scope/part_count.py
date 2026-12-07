"""Static/executed Toffolis of kit pieces: one GF12 mul_xor, hankel (tri, A_j = sum B_(i+j+1) S_i), convert pieces."""
import sys
import numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/kickmix')
import kickmix as km
sys.modules['circ'] = km
KIT = '/home/sajid/Work/google_quantum_ai/external/thembones_milestone-generators/dqi/kit/kv_unfused5/playbook/kit/decoder'
sys.path[:0] = [KIT, KIT + '/final_decoder', KIT + '/exp/convert']
sys.dont_write_bytecode = True
from exp.decoder.common import ar
import kernels as K

def run(name, fn, nwords):
    b = km.CircuitBuilder()
    W = [b.alloc_qubits(12) for _ in range(nwords)]
    fn(b, W)
    c = b.finish_circuit()
    reg = km.array([q for w in W for q in w])
    sim = km.Simulator(batch_size=64, debug_print=False, counting_operations=True, seed=3)
    sim.write_across_shots(reg, np.random.default_rng(2).integers(0, 2, size=(len(reg), 64)).astype(bool))
    sim.do(c)
    print(f'{name:28s} static {c.operation_statistics().num_toffoli_like:7d} exec {sim.operation_statistics().num_toffoli_like/64:9.1f} Q {c.num_qubits}')

run('mul_xor (GF12 x*y->z)', lambda b, W: ar.mul_xor(b, W[0], W[1], W[2]), 3)
run('mul_xor0', lambda b, W: ar.mul_xor0(b, W[0], W[1], W[2]), 3)
run('hankel fwd (tri n=35)', lambda b, W: K.hankel(b, W[:35], W[35:]), 70)
run('hankel fwd+rev', lambda b, W: (K.hankel(b, W[:35], W[35:]), K.hankel(b, W[:35], W[35:], True)), 70)
