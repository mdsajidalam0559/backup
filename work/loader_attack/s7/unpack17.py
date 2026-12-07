import base64, hashlib, pickle, numpy as np
src = open('/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/nb/v17_cell5.py').read()
i = src.index("PACK = r'''") + len("PACK = r'''"); j = src.index("'''", i)
blob = base64.b85decode(src[i:j].replace('\n', ''))
assert hashlib.sha256(blob).hexdigest() == '74bd542689ad57340215541a021c741c2dda09f316a684811b71ff17bd126399'
KS = [[2, 132, 16], [3, 132, 17], [4, 132, 17], [6, 132, 17], [8, 127, 0], [9, 132, 17], [10, 132, 17], [12, 132, 17], [13, 127, 0], [14, 123, 0]]
pos = 0; L = {}
def take(shape):
    global pos
    n = int(np.prod(shape)); a = np.frombuffer(blob[pos:pos + n], np.uint8).reshape(shape); pos += n; return a
for k, nP, early in KS:
    nf, nm = (100, 9) if early else (99, 8)
    L[k] = dict(early=early, cols=(7, 14), ands=take((68, 6)).copy(), B=np.unpackbits(take((nm, 10)), axis=1)[:, :77], U=np.unpackbits(take((nP, 13)), axis=1)[:, :nf], V=np.unpackbits(take((nP, 13)), axis=1)[:, :nf],
                M=np.unpackbits(take((nP, 4)), axis=1)[:, :30], R=np.unpackbits(take((30, 13)), axis=1)[:, :nf])
assert pos == len(blob)
pickle.dump(L, open('gp17_desc.pkl', 'wb'))
