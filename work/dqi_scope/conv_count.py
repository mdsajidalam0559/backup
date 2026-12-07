"""Static Toffoli count of the kit's convert/unconvert and scan on fresh registers (ThemBones kv_unfused5 final_decoder)."""
import sys, os
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/kickmix')
import kickmix as km
sys.modules['circ'] = km
KIT = '/home/sajid/Work/google_quantum_ai/external/thembones_milestone-generators/dqi/kit/kv_unfused5/playbook/kit/decoder'
sys.path[:0] = [KIT, KIT + '/final_decoder']
sys.dont_write_bytecode = True
from final_decoder.conversion import convert_safe
b = km.CircuitBuilder()
A = [b.alloc_qubits(12) for _ in range(35)]
B = [b.alloc_qubits(12) for _ in range(35)]
def tof():
    c = b.finish_circuit(); s = c.operation_statistics(); return s.num_toffoli_like, c.num_qubits
t0 = tof(); print('start', t0)
ct = convert_safe(b, A, B, monic_root=True)
t1 = tof(); print('convert', t1[0]-t0[0], 'Q', t1[1])
convert_safe(b, A, B, True, phase_token=ct)
t2 = tof(); print('unconvert', t2[0]-t1[0], 'Q', t2[1])
