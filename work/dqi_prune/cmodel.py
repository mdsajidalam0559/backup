"""Run ThemBones kit's classical confluent-extract model on our error patterns (no kit code modified)."""
import sys, importlib.util
KIT = '/home/sajid/Work/google_quantum_ai/external/thembones_milestone-generators/dqi/kit/kv_unfused5/playbook/kit/decoder'
spec = importlib.util.spec_from_file_location('cfmodel', KIT + '/exp/confluent_extract/model.py')
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
f = M.f
from fail_ana import shot, pw
def case_from(pos, val, h=35):
    P = M.constants(h)[2]
    roots = [pw(int(p)) for p in pos]
    weights = [f.mul(f.mul(int(v), X), f.ev(P, X)) for v, X in zip(val, roots)]
    c = M.instance(h, roots, weights)
    return c
def run(pos, val, h=35):
    c = case_from(pos, val, h)
    s = c['syndrome']
    jet = M.initial(s, h); ev = []
    heads = M.extract(jet, h, events=ev)
    ref = M.polynomial_oracle(c['N'], c['D'], h)
    out = dict(k=len(pos), events=[(e['kind'], e.get('head'), e.get('target'), e.get('derivative_nonzero')) for e in ev],
               pole=ref['pole'], term=ref['termination'], heads_match=(heads == ref['heads']) if ref['pole'] is None else None)
    try:
        pairs = [heads[i:i + 2] for i in range(0, len(heads), 2)]
        A, B, tail = M.cf_audit.synth(f, M.constants(h)[1], pairs)
        out['ratio_ok'] = f.pmul(A, c['D']) == f.pmul(B, c['N'])
        out['sqfree'] = f.gcd(B, f.derivative(B)) == [1]
    except Exception as e:
        out['synth_err'] = repr(e)[:80]
    return out, s
if __name__ == '__main__':
    meta = sys.argv[1]
    for bs in sys.argv[2:]:
        b, s_ = map(int, bs.split(':')); k, pos, val = shot(meta, b, s_)
        r, syn = run(pos, val)
        print(bs, r)
