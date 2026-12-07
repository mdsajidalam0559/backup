"""Executed Toffoli count of the kit's convert / unconvert (ThemBones kv_unfused5 final_decoder), random A,B inputs."""
import sys
import numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/kickmix')
import kickmix as km
sys.modules['circ'] = km
KIT = '/home/sajid/Work/google_quantum_ai/external/thembones_milestone-generators/dqi/kit/kv_unfused5/playbook/kit/decoder'
sys.path[:0] = [KIT, KIT + '/final_decoder']
sys.dont_write_bytecode = True
from final_decoder.conversion import convert_safe

def build(which):
    b = km.CircuitBuilder()
    A = [b.alloc_qubits(12) for _ in range(35)]
    B = [b.alloc_qubits(12) for _ in range(35)]
    ct = convert_safe(b, A, B, monic_root=True)
    if which == 'both':
        convert_safe(b, A, B, True, phase_token=ct)
    c = b.finish_circuit()
    return c, km.array([q for w in A + B for q in w])

for which in ('fwd', 'both'):
    c, reg = build(which)
    sim = km.Simulator(batch_size=256, debug_print=False, counting_operations=True, seed=5)
    sim.use_same_registers_as(c) if False else None
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, size=(len(reg), 256)).astype(bool)
    sim.write_across_shots(reg, bits)
    sim.do(c)
    st = sim.operation_statistics()
    print(which, 'static', c.operation_statistics().num_toffoli_like, 'exec/shot', st.num_toffoli_like / 256, 'Q', c.num_qubits)
    if which == 'both':
        back = sim.read_across_shots(reg)
        print('  roundtrip exact on', int((back == bits).all(axis=0).sum()), 'of 256')
