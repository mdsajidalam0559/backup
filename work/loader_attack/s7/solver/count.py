# count model: block with o outputs, low dim l, C dim c (75): min V dim such that expected # solutions >= 1
from math import comb, log2, ceil
def best(o, l, c=75, extra=0, verbose=False):
    Q = o * l - c; res = None
    for w in range(0, Q + 1):
        V = c + w; N = ceil(V / 2); half = V % 2
        cod = 2 * (Q - l - w + 2) if Q - l - w + 2 > 0 else 0
        p = -cod
        ng = N - half   # full products need k>=2
        lg = w * (Q - w) + log2(comb(2 ** o - 1, ng)) + ng * p + extra if ng <= 2 ** o - 1 else -1e9
        if verbose: print(o, l, w, V, N, cod, round(lg, 1))
        if lg >= 0 and res is None: res = (V, N, round(lg, 1))
    return res
if __name__ == "__main__":
 for o in range(5, 11):
  for l in (13, 12, 11, 10):
    print(f'o={o} l={l}:', best(o, l), ' +100 bits:', best(o, l, extra=100), ' +300:', best(o, l, extra=300))
