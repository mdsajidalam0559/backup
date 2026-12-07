from lanesim import LaneSim, sim
hdr, ops = sim.parse('v9.kmx')
s = LaneSim(nl=4096)
for i, op in enumerate(ops):
    if 32630 <= i <= 32710 or 34310 <= i <= 34390 or 35260 <= i <= 35310:
        z = [q for q in range(37) if s.W[q] == 0]
        print(i + 1, sim.op_text(op)[:28].ljust(28), 'depth', len(s.stack) - 1, 'zero wires', z)
    s.step(op, i)
