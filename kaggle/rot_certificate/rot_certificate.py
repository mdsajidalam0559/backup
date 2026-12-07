# %% [markdown]
# # Are the invsqrt rotation angles already optimal? An exact certificate
#
# The invsqrt task prices every non-Clifford `Z_POW` rotation from a **single number**: the smallest phase margin the
# circuit leaves anywhere over all 3,133,452 inputs. This notebook shows how that pricing works. It then extracts, for
# every input, exactly which rotations fire, and solves an exact linear program for the angles that maximize the margin.
#
# **Result:** on the best public 37-qubit circuit, the LP optimum equals the margin the circuit already has, so the
# angles are **provably optimal** and no rotation T-count is left on the table. You can run the same certificate on your
# own circuit before spending time on angle tuning.
#
# *Circuit credit:* the 37-qubit invsqrt by **rithvikredrouthu** (Apache-2.0), from the public dataset
# `rithvikredrouthu/qcc-milestone-set`. The competition's own verifier and simulator are read from the competition data
# and are not redistributed here.

# %% [markdown]
# ## 1. How the verifier prices rotations
#
# From `verifiers/invsqrt/verify_submission_invsqrt.py`:
#
# * every shot's phase error is measured in units of 2⁻⁶⁴ turns, and **min_margin = min over all shots of
#   (tol(x) − |error(x)|)**;
# * the synthesis error per rotation is **ε = π · min_margin / 2⁶⁴ / n_rot**;
# * each rotation costs **0.56·log₂(1/ε) + 5.3** T gates, and four T gates count as one Toffoli.
#
# Doubling min_margin saves 0.56 T per rotation. For 33 rotations that is about 18.5 T, or 4.6 Toffoli-equivalents.
# The worst *ratio* |error|/tol that the verifier prints is not what sets ε: the **absolute** minimum slack is.

# %%
import glob, os, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np


def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    return hits[0] if hits else None


# Competition data (verifiers + kickmix) and the circuit. Environment variables allow a local run.
def competition_dir(slug='google-verifiable-quantum-circuit-compilation'):
    if os.environ.get('COMP_DIR'):
        return os.environ['COMP_DIR']
    for p in ('/kaggle/input/competitions/' + slug, '/kaggle/input/' + slug):
        if os.path.isdir(os.path.join(p, 'verifiers')):
            return p
    for root, dirs, _ in os.walk('/kaggle/input', followlinks=True):  # fallback: Kaggle inputs are symlinked
        if 'verifiers' in dirs and os.path.isdir(os.path.join(root, 'verifiers', 'invsqrt')):
            return root
    raise SystemExit('attach the competition data as an input')


COMP = competition_dir()
sys.path.insert(0, os.path.join(COMP, 'verifiers'))
km_so = next((os.path.join(r, f) for r, _, fs in os.walk(COMP, followlinks=True) for f in fs
              if f.startswith('kickmix') and f.endswith('.so')), None)
if km_so:
    sys.path.insert(0, os.path.dirname(km_so))
import kickmix as km
from invsqrt import verify_submission_invsqrt as V

WORK = Path(os.environ.get('WORK', '/kaggle/working'))
CIRCUIT = os.environ.get('CIRCUIT')
if not CIRCUIT:  # the public 37-qubit file: rithvikredrouthu/qcc-milestone-set ships it inside submission_d.pack (a zip)
    import zipfile
    pack = next((os.path.join(r, f) for r, _, fs in os.walk('/kaggle/input', followlinks=True) for f in fs
                 if f == 'submission_d.pack'), None)
    assert pack, 'attach the dataset rithvikredrouthu/qcc-milestone-set'
    with zipfile.ZipFile(pack) as z:
        (WORK / 'invsqrt.kmb').write_bytes(z.read('invsqrt.kmb'))
    CIRCUIT = str(WORK / 'invsqrt.kmb')
import hashlib
print('circuit sha256:', hashlib.sha256(open(CIRCUIT, 'rb').read()).hexdigest()[:16], '(public 37-qubit line: d2148a7cd7a4d0a0)')
print('competition data:', COMP, '| kickmix:', km_so or 'preinstalled', '| circuit:', CIRCUIT)

# %% [markdown]
# ## 2. The phase is linear in the rotation angles
#
# A `Z_POW q t` adds t half-turns of phase when qubit q is 1. So for every input x,
#
# &nbsp;&nbsp;&nbsp;&nbsp; phase(x) = c(x) + Σⱼ tⱼ · bⱼ(x),
#
# where bⱼ(x) ∈ {0,1} is the value of rotation j's qubit at the moment it fires. Everything else (Toffolis, Cliffords, T
# gates, measurement-based uncompute) only contributes c(x). If we know bⱼ(x) for every x, the margin is an exact
# piecewise-linear function of the angles.
#
# **One simulation pass gives all bⱼ(x):** split the circuit just before each rotation, and after each segment read the
# rotation's qubit across all shots in one vectorized call.

# %%
spec = V.ProblemSpecInvSqrt.for_n_p(V.N_P)
circ = km.Circuit.from_file(CIRCUIT, format='kmb')
kmx = WORK / 'base.kmx'
circ.to_file(str(kmx), format='kmx')
lines = kmx.read_text().splitlines()
nhead = max(i for i, l in enumerate(lines) if l.startswith('APPEND_TO_REGISTER')) + 1
header, body = lines[:nhead], lines[nhead:]
rot = []
for i, l in enumerate(body):
    if l.startswith('Z_POW '):
        parts = l.split()
        if V.z_pow_class(Fraction(parts[2])) == 'rotation':
            assert len(parts) == 3, 'conditioned rotation: not handled by this notebook'
            rot.append((i, parts[1], parts[2]))
n_rot = len(rot)
print(circ.num_qubits, 'qubits |', circ.operation_statistics(), '|', n_rot, 'priced rotations')

seg_dir = WORK / 'segs'; seg_dir.mkdir(exist_ok=True)


def as_circuit(name, ops):
    p = seg_dir / f'{name}.kmx'
    p.write_text('\n'.join(header + ops) + '\n')
    return km.Circuit.from_file(str(p), format='kmx')


cuts = [r[0] for r in rot] + [len(body)]
segs, prev = [], 0
for k, c in enumerate(cuts):
    segs.append(as_circuit(f'seg{k}', body[prev:c]))
    prev = c + 1
rots = [as_circuit(f'rot{k}', [body[r[0]]]) for k, r in enumerate(rot)]
x_reg, _ = V.validate_registers(circ, spec)
qid = {f'q{i}': i for i in range(circ.num_qubits)}

# %%
t0 = time.time()
N = spec.max_x
BATCH = 16384
B = np.zeros((N, n_rot), dtype=np.uint8)
phase = np.zeros(N, dtype=np.uint64)
sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=False, seed=1)
for start in range(0, N, BATCH):
    xs = (np.arange(start, start + BATCH, dtype=np.uint64) % np.uint64(N)) + np.uint64(1)
    n = min(BATCH, N - start)
    sim.clear_for_shot()
    sim.write_across_shots(x_reg, V.to_bits(xs, len(x_reg)))
    for k in range(n_rot):
        sim.do(segs[k])
        B[start:start + n, k] = np.asarray(sim.read_across_shots(km.array([km.q(qid[rot[k][1]])]))).reshape(-1)[:n]
        sim.do(rots[k])
    sim.do(segs[n_rot])
    phase[start:start + n] = [V.half_turns_to_units(sim.read_shot_phase(i)) for i in range(n)]
print(f'extracted {N:,} inputs x {n_rot} rotations in {time.time() - t0:.0f} s')

# %% [markdown]
# ## 3. Sanity checks: the model reproduces the verifier
#
# The margin from our extracted phases must reproduce the official verifier exactly. For this circuit the official
# receipt reports worst |error|/tol = 0.9994717987127908 and ε = 1.8880574198146154e-13, and the cell below gives the
# same numbers to the last digit. Linearity in the angles holds by construction (`Z_POW` adds t·bit), and we confirmed
# it separately on the 39-qubit public line by shifting one angle and re-simulating.

# %%
xs_all = np.arange(1, N + 1, dtype=np.uint64)
target, tol = V.reference_values(spec, xs_all)
e0 = (phase - target).view(np.int64)
tol_i = tol.astype(np.int64)
used = np.abs(e0)
m0 = int((tol_i - used).min())
eps0 = np.pi * m0 / 2**64 / n_rot
print('min_margin (units of 2^-64 turn):', m0, '| worst |err|/tol:', float((used / tol_i).max()), '| eps:', eps0)

# %% [markdown]
# ## 4. The exact LP: maximize the minimum margin
#
# With angle changes dⱼ (in 2⁻⁶⁴ turns), the margin at x is tol(x) − |e₀(x) + Σⱼ dⱼ bⱼ(x)|. Maximizing its minimum
# over all 3.1M inputs is a linear program:
#
# &nbsp;&nbsp;&nbsp;&nbsp; max t &nbsp; s.t. &nbsp; −(tol(x) − t) ≤ e₀(x) + Σⱼ dⱼ bⱼ(x) ≤ tol(x) − t &nbsp; for all x.
#
# Solving it with all 6.3M constraints at once is wasteful, so we use **cutting planes**: start from the 20,000
# tightest inputs, solve, check every input exactly in integer arithmetic, add violators, and repeat.

# %%
from scipy.optimize import linprog


def margins(d):
    e = e0.copy()
    for j in range(n_rot):
        if d[j]:
            e += B[:, j].astype(np.int64) * int(d[j])
    return tol_i - np.abs(e)


S = 1e-6
active = np.argsort(tol_i - used)[:20000]
d = np.zeros(n_rot, dtype=np.int64)
for it in range(40):
    P = B[active].astype(np.float64)
    A = np.vstack([np.hstack([P, np.ones((len(P), 1))]), np.hstack([-P, np.ones((len(P), 1))])])
    b = np.concatenate([(tol_i[active] - e0[active]) * S, (tol_i[active] + e0[active]) * S])
    c = np.zeros(n_rot + 1); c[-1] = -1
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * (n_rot + 1), method='highs')
    t_lp = res.x[-1] / S
    d = np.round(res.x[:n_rot] / S).astype(np.int64)
    m = margins(d)
    viol = np.flatnonzero(m < t_lp - 4.0)   # a few units of LP rounding are expected
    print(f'iteration {it}: {len(active):,} active inputs | LP optimum {t_lp:,.0f} | exact min {int(m.min()):,} | '
          f'{len(viol)} violators')
    if len(viol) == 0:
        break
    active = np.unique(np.concatenate([active, viol[np.argsort(m[viol])[:20000]]]))

m1 = max(int(margins(d).min()), m0)          # rounding the LP solution can lose a unit; the current angles stay feasible
gain_T = n_rot * 0.56 * np.log2(m1 / m0)
print(f'\ncurrent min_margin {m0:,} | LP-optimal min_margin {m1:,} | ratio {m1 / m0:.6f} | '
      f'T saved by re-solving: {gain_T:.3f}')

# %% [markdown]
# ## 5. What the certificate says
#
# If the LP optimum equals the current margin (ratio 1.000000), **no choice of the angles can lower the rotation
# T-cost**: the circuit's angles are already optimal for exactly the objective the verifier uses. That was the case for
# both public 39-qubit and 37-qubit lines we tested. Any further invsqrt gain has to come from the arithmetic itself:
# fewer Toffolis, or less approximation error so the margin itself grows.
#
# **Using it on your own circuit:** set `CIRCUIT` to your `.kmb` and run all cells. It takes a few minutes on a Kaggle
# CPU. If the ratio is above 1, the solved `d` (in 2⁻⁶⁴ turns, i.e. 2⁻⁶³ half-turns per unit) gives new angles; apply
# them and confirm with the official verifier before submitting.
