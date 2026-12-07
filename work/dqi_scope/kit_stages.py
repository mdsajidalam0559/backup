"""Per-stage static Toffolis of the ThemBones kit final_decoder (no scan built; scan replaced by nothing)."""
import sys, time
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/kickmix')
import kickmix as km
sys.modules['circ'] = km
KIT = '/home/sajid/Work/google_quantum_ai/external/thembones_milestone-generators/dqi/kit/kv_unfused5/playbook/kit/decoder'
sys.path[:0] = [KIT, KIT + '/final_decoder']
sys.dont_write_bytecode = True
import final_decoder.decode as D
from final_decoder.conversion import convert_safe
b = km.CircuitBuilder()
S = [b.alloc_qubits(12) for _ in range(70)]
E = [b.alloc_bits(12) for _ in range(4095)]
last = [0]
def mark(name):
    c = b.finish_circuit(); t = c.operation_statistics().num_toffoli_like
    print(f'{name:16s} static {t-last[0]:7d}  cum {t:7d}  Q {c.num_qubits}  ops {len(c)}  {time.strftime("%X")}', flush=True); last[0] = t
mt = D.baseline.project(b, S, E); mark('mask_projection')
D.linear_words(b, S, D.matrix); mark('initial')
et = D.extraction(b, S); mark('extract')
A, B, undo = D.synthesize(b, S, et['pole']); mark('synthesis')
ct = convert_safe(b, A, B, monic_root=True); mark('convert')
convert_safe(b, A, B, True, phase_token=ct); mark('unconvert')
undo(); mark('unsynthesis')
D.extraction(b, S, True, et); mark('unextract')
D.linear_words(b, S, D.matrix, True); mark('uninitial')
D.baseline.restore(b, E, mt); mark('restore_masks')
