"""zeroproof.py T q1,q2,...: structural proof that wires are 0 at op T: walk back to the last depth-0 unconditioned
R/HMR of each wire; every top-level PUSH block in between that touches the wire must end its touches with an
R/HMR at block depth 1 without own condition (so the wire is 0 after the block whether or not it runs)."""
import sys, dump
k = dump.opener()
T = int(sys.argv[1]); wires = [int(x) for x in sys.argv[2].split(',')]
L = int(sys.argv[3]) if len(sys.argv) > 3 else 400000
ops = list(dump.gen(k, T - L, T))
# depth at T-L is assumed 0 if the scan never goes negative
d = 0; depth = []; blk = []; bid = -1
for p, nm, args, c in ops:
    if nm == 'PUSH_CONDITION':
        if d == 0: bid += 1
        d += 1; depth.append(-1); blk.append(bid); continue
    if nm == 'POP_CONDITION':
        d -= 1; assert d >= 0, 'window starts inside a block'; depth.append(-1); blk.append(bid); continue
    depth.append(d); blk.append(bid if d > 0 else -1)
assert d == 0
for q in wires:
    touches = [i for i, (p, nm, args, c) in enumerate(ops) if any(t == 'q' and v == q for t, v in args)]
    t0 = None
    for i in reversed(touches):
        p, nm, args, c = ops[i]
        if depth[i] == 0:
            if nm in ('R', 'HMR') and c is None: t0 = i
            break
    if t0 is None: print(q, 'NO depth-0 reset found (last depth-0 touch is a write or none)'); continue
    ok = True; blocks = {}
    for i in touches:
        if i <= t0: continue
        if depth[i] == 0: ok = False; print(q, 'depth-0 touch after reset at', ops[i][0]); break
        blocks.setdefault(blk[i], []).append(i)
    for b, ts in blocks.items():
        i = ts[-1]; p, nm, args, c = ops[i]
        if not (nm in ('R', 'HMR') and c is None and depth[i] == 1): ok = False; print(q, 'block ends with', dump.fmt(*ops[i]), 'depth', depth[i])
    print(q, 'ZERO-PROVED' if ok else 'not proved', 'reset at', ops[t0][0], 'blocks', len(blocks))
