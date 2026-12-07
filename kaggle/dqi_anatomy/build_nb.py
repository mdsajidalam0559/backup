"""Build the DQI-anatomy Kaggle notebook (dqi_anatomy.ipynb) from cells defined here."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KMSIM = (HERE.parents[1] / 'tools' / 'kmsim' / 'kmsim.c').read_text()

cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n')})


md(r"""
# DQI decoder anatomy: where the 384k Toffolis go

**A measured look inside the public 889-qubit Reed–Solomon decoder, and which shortcuts it leaves (and doesn't leave) on the table.**

The DQI task costs `R(ε₊) × Q² × T`. In the public decoder, Q = 889 and 840 of those qubits are the mandatory syndrome register, so almost all the remaining room is in **T**, the mean Toffoli count per shot. This notebook measures where T is spent, how often each Toffoli actually *fires* under the verifier's own test distribution, and how many qubits really hold data along the circuit. Everything is computed live below.

**The circuit.** Syed Asad Ali's own v12 decoder (`7cbe8ecf…`, Apache-2.0, from his dataset [vqcc-own-circuit-portfolio](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio)). It is the base of the current public DQI lineage. We only read and simulate it; nothing is modified or redistributed here.

**The tool.** `kmsim`: a ~250-line bit-sliced C simulator, written for this notebook, that runs a `.kmx` circuit on thousands of shots at once and counts, **for every Toffoli-like gate, how many shots it fired on** (both controls 1 under the active condition stack). It also records how many qubits are non-zero at regular points in the circuit. It tracks values only (not phases), which is all these two questions need. It is checked below: every simulated shot restores its syndromes and returns all scratch qubits to 0.

**Headline results** (all reproduced in the cells below):

| Measurement | Result |
|---|---|
| Toffolis by phase | key-equation solver forward **~34%**, per-position Chien/Forney loop **~20%** (≈18 per position), solver reverse **~47%** |
| Gates that never fire on 16,384 sampled shots | **~1.3%** of Toffolis; another ~2% fire with probability ≤ 1e-4 |
| Gates firing on 10–50% of shots | **~84%**: ordinary arithmetic, no large special-case block |
| Qubits holding data | full 889 on **~14%** of the circuit, ≥ 880 on ~18%, in hundreds of separate windows |
| Reverse vs forward | reverse runs more measure-and-erase and CCZ phase payments: it re-derives values the forward pass erased to save qubits |
""")

md(r"""
## 0. Setup

`kickmix` 1.0.0 from PyPI (the same engine as the competition's `kickmix.so`; it reproduces the official baseline scores bit-exactly), the competition's verifier (for the exact DQI test distribution), and the circuit. Internet must be on for the `pip` step.
""")

code(r"""
import subprocess, sys, os, glob, hashlib, time, json
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kickmix==1.0.0'], check=True)
import numpy as np
import kickmix as km
import matplotlib.pyplot as plt

COMP = next(p for p in glob.glob('/kaggle/input/**/verifiers/dqi', recursive=True))
sys.path.insert(0, os.path.dirname(COMP))
from dqi import verify_submission_dqi as V

CIRCUIT = next(p for p in glob.glob('/kaggle/input/**/dqi.kmb', recursive=True) if 'vqcc-own-circuit-portfolio' in p)
h = hashlib.sha256(open(CIRCUIT, 'rb').read()).hexdigest()
print('circuit', CIRCUIT, h[:12])
assert h.startswith('7cbe8ecf'), 'expected Syed Asad Ali v12 decoder 7cbe8ecf'
WORK = '/kaggle/working'

# Chart style: one series per chart, light surface, recessive axes.
BLUE, INK, INK2, GRID, SURF = '#2a78d6', '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 11})
""")

code(r"""
c = km.Circuit.from_file(CIRCUIT, format='kmb')
stats = dict(c.operation_statistics())
print(f'qubits {c.num_qubits}, classical bits {c.num_bits}, instructions {len(c):,}')
print({k: stats[k] for k in ('CCX', 'CCZ', 'CSWAP', 'HMR', 'CX', 'CZ', 'PUSH_CONDITION') if k in stats})
KMX = f'{WORK}/dqi.kmx'
c.to_file(KMX, format='kmx')
del c
HEADER = int(subprocess.run(f"grep -c -E '^(APPEND_TO_REGISTER|REGISTER)' {KMX}", shell=True, capture_output=True, text=True).stdout)
print('register header lines', HEADER)
""")

md(r"""
## 1. Where the Toffolis sit along the instruction stream

Count Toffoli-like gates (`CCX`, `CCZ`, `CSWAP`) and measure-and-erase operations (`HMR`) in bins of 100,000 instructions. The per-position loop over the 4,095 codeword positions stands out as the block with by far the densest `HMR` traffic; everything before it is the forward key-equation solver and everything after it the reverse solver that restores the syndromes.
""")

code(r"""
BIN = 100_000
awk = ("awk -v H=%d -v B=%d 'NR>H{b=NR-H-1; k=int(b/B); if($1 ~ /^(CCX|CCZ|CSWAP)/) t[k]++; if($1==\"HMR\") h[k]++; n=k} "
       "END{for(i=0;i<=n;i++) printf \"%%d %%d\\n\", t[i]+0, h[i]+0}' %s") % (HEADER, BIN, KMX)
hist = np.array([list(map(int, l.split())) for l in subprocess.run(awk, shell=True, capture_output=True, text=True).stdout.split('\n') if l])
tof, hmr = hist[:, 0], hist[:, 1]
loop = np.flatnonzero(hmr >= 0.6 * hmr.max()); a, b = loop.min(), loop.max()
stage_tof = {'forward solver': tof[:a].sum(), 'per-position loop': tof[a:b + 1].sum(), 'reverse solver': tof[b + 1:].sum()}
LOOP_START, LOOP_END = a * BIN, (b + 1) * BIN
total = sum(stage_tof.values())
for k, v in stage_tof.items():
    print(f'{k:18s} {v:9,d} Toffolis  {v / total:6.1%}')
print(f'total {total:,}; loop ≈ {stage_tof["per-position loop"] / 4095:.1f} Toffolis per codeword position')

fig, ax = plt.subplots(figsize=(11, 3.4))
x = np.arange(len(tof)) * BIN / 1e6
ax.bar(x, tof, width=BIN / 1e6 * 0.9, color=BLUE, linewidth=0)
for name, (lo, hi) in {'forward solver': (np.flatnonzero(tof)[0], a), 'per-position loop': (a, b + 1), 'reverse solver': (b + 1, np.flatnonzero(tof)[-1])}.items():
    ax.annotate(f'{name}\n{stage_tof[name]:,} ({stage_tof[name] / total:.0%})', xy=((lo + hi) / 2 * BIN / 1e6, tof.max() * 1.02),
                ha='center', va='bottom', fontsize=10, color=INK2)
ax.axvspan(a * BIN / 1e6, (b + 1) * BIN / 1e6, color=GRID, alpha=0.5, linewidth=0)
ax.set_xlabel('instruction index (millions)'); ax.set_ylabel('Toffolis per 100k instructions')
ax.set_ylim(0, tof.max() * 1.35); ax.set_title('Toffoli density along the decoder', loc='left', fontsize=13)
plt.tight_layout(); plt.show()
""")

md(r"""
**Reading it.** The key-equation solver dominates: forward and reverse together are about 80% of the Toffolis. The per-position Chien/Forney loop is already cheap (≈18 Toffolis per position) because the Forney division has been replaced by a polynomial preimage, leaving essentially a zero test per position.

The reverse costs noticeably more than the forward. The gate mix below shows why.
""")

code(r"""
awk2 = ("awk -v H=%d -v A=%d -v B=%d 'NR>H{b=NR-H-1; r=(b<A?\"forward\":(b<B?\"loop\":\"reverse\")); c[r\" \"$1]++} "
        "END{for(k in c) print k, c[k]}' %s") % (HEADER, LOOP_START, LOOP_END, KMX)
mix = {}
for line in subprocess.run(awk2, shell=True, capture_output=True, text=True).stdout.split('\n'):
    if line:
        r, op, n = line.split(); mix.setdefault(r, {})[op] = int(n)
print(f"{'gate':8s} {'forward':>10s} {'reverse':>10s}")
for op in ('CCX', 'CCZ', 'CSWAP', 'HMR', 'CZ', 'SWAP'):
    print(f"{op:8s} {mix['forward'].get(op, 0):>10,d} {mix['reverse'].get(op, 0):>10,d}")
""")

md(r"""
**Reading it.** The reverse pass runs thousands more measure-and-erase operations (`HMR`) and pays phases with `CCZ` gates that the forward pass does not need. It is *recomputing* values that the forward pass deliberately threw away, and erasing them a second time. That is a qubit-for-Toffoli trade: at `Q²` pricing one qubit is worth roughly 860 Toffolis here, so the extra reverse cost corresponds to about twenty qubits of storage that the design chose not to hold.
""")

md(r"""
## 2. The test distribution and the price of a failed shot

The verifier draws error weights from DQI's optimal distribution. Weights below about 20 essentially never occur, which is why the public decoder can skip them (the "cutoff" idea). The repetition factor `R(ε₊)` turns failed shots into cost through a one-sided Clopper–Pearson bound at confidence 1 − 2⁻¹²⁸.
""")

code(r"""
spec = V.ProblemSpecDQI.benchmark_instance()
p = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
cdf = np.cumsum(p)
for w in (17, 19, 22, 25, 30, 35):
    print(f'P(weight <= {w:2d}) = {cdf[w]:.2e}')
N = spec.num_shots
R0 = V.repetition_overhead(V.clopper_pearson_upper_bound(0, N))
ks = np.array([0, 1, 2, 5, 10, 20, 50, 100])
Rs = np.array([V.repetition_overhead(V.clopper_pearson_upper_bound(int(k), N)) for k in ks])
for k, r in zip(ks, Rs):
    print(f'{k:3d} failed shots of {N:,}: R = {r:.4f}  (+{100 * (r / R0 - 1):4.1f}% cost)')

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(ks, 100 * (Rs / R0 - 1), color=BLUE, linewidth=2, marker='o', markersize=8)
for k, r in zip(ks, Rs):
    if k in (10, 50, 100):
        ax.annotate(f'+{100 * (r / R0 - 1):.1f}%', (k, 100 * (r / R0 - 1)), textcoords='offset points', xytext=(-6, 8), color=INK2, fontsize=10)
ax.set_xlabel('failed shots out of 102,400'); ax.set_ylabel('cost increase (%)')
ax.set_title('DQI: what a failed shot costs', loc='left', fontsize=13)
plt.tight_layout(); plt.show()
""")

md(r"""
**Reading it.** Failures are cheap at first (about +0.5% each for the first few), so a decoder may trade a small, *measured* failure rate for fewer Toffolis. The question is whether the decoder contains large blocks that only serve rare inputs. The firing profile answers that.
""")

md(r"""
## 3. `kmsim`: per-gate firing counts and live width

The simulator source is below. It parses the `.kmx` once, keeps every qubit and classical bit as a bit-sliced array (64 shots per machine word), honours `if b` conditions and the `PUSH_CONDITION` stack, draws `HMR` outcomes at random, and ignores phase gates. For each Toffoli-like gate it counts the shots on which it fired. With `KMSIM_PROBE_EVERY=P` it also records, every P instructions, which qubits are non-zero on at least one shot.
""")

code("%%writefile /kaggle/working/kmsim.c\n" + KMSIM)

code(r"""
print(subprocess.run('gcc -O3 -march=native -o /kaggle/working/kmsim /kaggle/working/kmsim.c', shell=True, capture_output=True, text=True))
""")

md(r"""
Inputs come straight from the verifier's sampler (`sample_shots`), so the shots follow exactly the distribution the leaderboard uses. 4 batches × 4,096 = 16,384 shots.
""")

code(r"""
def register_ids(kmx):
    regs, members = {}, {}
    with open(kmx) as f:
        for line in f:
            if line.startswith('APPEND_TO_REGISTER'):
                _, el, r = line.split(); members.setdefault(r, []).append(int(el[1:]))
            elif line.startswith('REGISTER'):
                _, r, name = line.split(maxsplit=2); regs[name.strip().strip('"')] = r
            elif members:
                break
    return {name: members[r] for name, r in regs.items()}

ids = register_ids(KMX)
qids = np.array([q for i in range(spec.n) for q in ids[f'S{i}']], dtype=np.int32)
bids = np.array([b for j in range(spec.m) for b in ids[f'E{j}']], dtype=np.int32)
tables = V.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(2026)
W, BATCHES = 64, 4
shots = W * 64
with open(f'{WORK}/in.bin', 'wb') as f:
    np.array([BATCHES, W, len(qids), len(bids)], dtype=np.int32).tofile(f); qids.tofile(f); bids.tofile(f)
    for _ in range(BATCHES):
        syn, mbuc, _ = V.sample_shots(spec, tables, rng, shots)
        for vals, nreg in ((syn, spec.n), (mbuc, spec.m)):
            packed = np.empty((nreg, spec.degree, shots // 8), dtype=np.uint8)
            for k in range(spec.degree):
                packed[:, k, :] = np.packbits(((vals >> k) & 1).astype(np.uint8).T, axis=1, bitorder='little')
            packed.reshape(nreg * spec.degree, shots // 8).view(np.uint64).tofile(f)
t0 = time.time()
r = subprocess.run(f'/kaggle/working/kmsim {KMX} {WORK}/in.bin {WORK}/out.bin', shell=True, capture_output=True, text=True,
                   env=dict(os.environ, KMSIM_PROBE_EVERY='2000'))
print(r.stderr.strip().splitlines()[-1], f'({time.time() - t0:.0f} s)')
""")

md(r"""
The last line is the simulator's own sanity check: every shot must restore its syndrome qubits and leave every scratch qubit at 0 (this decoder decodes every weight the sampler produced). Now the firing profile.
""")

code(r"""
with open(f'{WORK}/out.bin', 'rb') as f:
    n_t = int(np.fromfile(f, np.int64, 1)[0]); fires = np.fromfile(f, np.uint64, n_t).astype(np.int64)
    lines = np.fromfile(f, np.int64, n_t); nshots = int(np.fromfile(f, np.uint64, 1)[0])
pf = fires / nshots
stage = np.where(lines < LOOP_START, 0, np.where(lines < LOOP_END, 1, 2))
print(f'{n_t:,} Toffoli-like gates over {nshots:,} shots')
for thr in (0, 1e-4, 1e-3, 1e-2):
    m = pf <= thr
    print(f'fire probability <= {thr:<6g}: {m.sum():7,d} gates ({m.mean():5.2%})   union bound on added failure rate {pf[m].sum():.2e}')
edges = [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0001]
counts = [int(((pf >= lo) & (pf < hi)).sum()) if lo > 0 else int((pf < hi).sum()) for lo, hi in zip(edges[:-1], edges[1:])]
labels = ['never*', '1e-5–1e-4', '1e-4–1e-3', '1e-3–1e-2', '0.01–0.1', '0.1–0.5', '0.5–1']
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.bar(labels, counts, color=BLUE, width=0.6, linewidth=0)
for i, v in enumerate(counts):
    ax.annotate(f'{v:,}', (i, v), textcoords='offset points', xytext=(0, 4), ha='center', color=INK2, fontsize=10)
ax.set_yscale('log'); ax.set_ylabel('Toffoli-like gates (log scale)'); ax.set_xlabel('probability that the gate fires on a shot')
ax.set_title('How often each Toffoli fires', loc='left', fontsize=13)
plt.tight_layout(); plt.show()
print('* "never" = 0 of the sampled shots; the true probability is below about 2e-4 at this sample size.')
""")

md(r"""
**Reading it.** About 1–1.5% of the Toffolis never fired on these shots, and only a few percent fire with probability below 1e-3. The overwhelming majority fire on 10–50% of shots, which is what ordinary arithmetic on random field elements looks like. So there is **no large special-case block** to drop: even removing every rarely-firing gate saves only a couple of percent of T, while the union of their firing probabilities is already in the range where failed shots start to cost about as much as they save (section 2). Gains here have to come from different arithmetic, not from pruning.
""")

md(r"""
## 4. How many qubits actually hold data

Q is the circuit's highest qubit index, and the cost is quadratic in it. The probe below counts, every 2,000 instructions, the qubits that are non-zero on at least one shot. That is a lower bound on the live width at that point.
""")

code(r"""
with open(f'{WORK}/out.bin.probe', 'rb') as f:
    n_p, NQ, P = np.fromfile(f, np.int64, 3); pr = np.fromfile(f, np.uint8, n_p * NQ).reshape(n_p, NQ).astype(bool)
cnt = pr.sum(1)
for t in (889, 880, 870, 865):
    print(f'>= {t} qubits holding data: {np.mean(cnt >= t):5.1%} of the circuit')
runs = np.flatnonzero(np.diff(np.r_[0, (cnt >= 880).astype(int), 0]) == 1).size
print(f'separate windows at >= 880: {runs}')
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.plot(np.arange(n_p) * P / 1e6, cnt, color=BLUE, linewidth=1)
ax.axhline(840, color=INK2, linewidth=1, linestyle='--')
ax.annotate('840 mandatory syndrome qubits', (0.2, 840), textcoords='offset points', xytext=(0, -14), color=INK2, fontsize=10)
ax.set_ylim(820, 895); ax.set_xlabel('instruction index (millions)'); ax.set_ylabel('qubits non-zero (any shot)')
ax.set_title('Qubits holding data along the decoder (Q = 889)', loc='left', fontsize=13)
plt.tight_layout(); plt.show()
""")

md(r"""
**Reading it.** The decoder is at its full width of 889 for about 14% of its length and at 880 or more for about 18%, spread over hundreds of separate windows in all three phases. Lowering Q by even a dozen qubits would mean narrowing all of those windows at once. Together with section 1, this says where DQI's remaining headroom is: the arithmetic of the key-equation solver (forward plus reverse ≈ 80% of T), not pruning or peak-shaving.

## Credits and licences

- **Circuit**: Syed Asad Ali's v12 DQI decoder (`7cbe8ecf`), Apache-2.0, from [syed3000/vqcc-own-circuit-portfolio](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio). He credits a team of AI agents in his NOTICE; see his notebook for the full lineage.
- **Verifier, kickmix, task**: Google Quantum AI / Qualtran (competition data; `kickmix` from PyPI).
- **This notebook and `kmsim.c`**: Apache-2.0. Written with the help of Claude (Anthropic); measurements checked against the official verifier's own sampler.

Comments and corrections are welcome.
""")

nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                   'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
(HERE / 'dqi_anatomy.ipynb').write_text(json.dumps(nb, indent=1))
print('wrote', HERE / 'dqi_anatomy.ipynb', len(cells), 'cells')
