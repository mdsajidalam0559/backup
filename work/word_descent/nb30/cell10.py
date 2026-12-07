# --- The unmodified official verifiers on every file of the submission (and on the public chemistry it improves on) ---
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join([KICK, VER] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else [])))
def run_json(cmd, timeout=7200):
    r = subprocess.run([sys.executable] + cmd, cwd=VER, env=ENV, capture_output=True, text=True, timeout=timeout)
    out = r.stdout + r.stderr; dec = json.JSONDecoder(); payload = None
    for i, ch in enumerate(out):
        if ch == '{':
            try:
                obj, _ = dec.raw_decode(out[i:])
                if isinstance(obj, dict) and 'status' in obj: payload = obj
            except json.JSONDecodeError: continue
    return payload or {'status': 'NO_JSON', 'tail': out[-800:]}

def chem_dir(name, table):
    d = f'{WORK}/chem_{name}'; os.makedirs(d, exist_ok=True)
    for k in range(15): shutil.copy(f'{WORK}/public_loaders/angle_k_{k}.kmb', f'{d}/angle_k_{k}.kmb')
    shutil.copy(table, f'{d}/submission.npz'); return d

if BASE_KEY == 'maoxin123': CHEM = [("maoxin123's version 4 (3,357 loaders)", chem_dir('pub', BASE))]
else:                         # our weights now fit the new live words of batches 9 and 10, not maoxin123's words: quote version 29
    CHEM = []
    log("comparison, measured in version 29 (official verifier): maoxin123's 3,357 loaders with our weights of then 251,069,667.91; "
        "version 29 itself 249,055,638.49 (lambda_eff 46.914265624, T 13,108)")
CHEM.append(('dfthcsos', f'{SUB}/dfthcsos'))
RES = {}
for name, d in CHEM:
    RES[name] = run_json(['dfthcsos/verify.py', d])
    r = RES[name]; m = r.get('metrics', {})
    log(f'{name:42s}', r.get('status'), f"cost {r.get('score'):,.2f}  lambda_eff {r.get('lambda_eff'):.9f}  T {r.get('toffoli_count')}"
        f"  error_1 {m.get('error_1'):.12f}  error_2 {m.get('error_2'):.12f}  E_gap {m.get('E_gap'):.12f}")
RES['invsqrt'] = run_json(['invsqrt/verify_submission_invsqrt.py', f'{SUB}/invsqrt.kmb', '--max-workers', '4'])
r = RES['invsqrt']
log(f"invsqrt {shab(open(f'{SUB}/invsqrt.kmb', 'rb').read())[:8]}", r.get('status'), f"cost {r.get('score'):,.4f}  Toffolis/shot {r.get('toffoli_count'):.4f}  T/shot {r.get('t_count'):.4f}"
    f"  rotations {r.get('rotation_count')}  eps {r.get('rotation_eps'):.3e}")
RES['dqi'] = run_json(['dqi/verify_submission_dqi.py', f'{SUB}/dqi.kmb', '--max-workers', '4'])
KEYS = ('status', 'score', 'num_qubits', 'toffoli_count', 'value_errors', 'phase_errors')
log('dqi (its own default salt)', {k: RES['dqi'].get(k) for k in KEYS})
# Paired comparison: the same seed gives the same syndromes and measurement outcomes to both files, so the difference in
# mean Toffolis per shot is the saving itself, free of the shot-to-shot noise of different seeds.
PAIR = {name: run_json(['dqi/verify_submission_dqi.py', path, '--max-workers', '4', '--seed', '777'])
        for name, path in (('4b572141', f'{WORK}/dqi_4b572141.kmb'), ('this DQI', f'{SUB}/dqi.kmb'))}
for name, r in PAIR.items():
    log(f'dqi {name:9s} seed 777', {k: r.get(k) for k in KEYS}); assert r.get('status') == 'PASS', (name, r)
d_tof = PAIR['this DQI']['toffoli_count'] - PAIR['4b572141']['toffoli_count']
print(f'paired saving: {d_tof:+.4f} Toffolis per shot; failed shots {PAIR["4b572141"]["value_errors"] + PAIR["4b572141"]["phase_errors"]} '
      f'(4b572141) and {PAIR["this DQI"]["value_errors"] + PAIR["this DQI"]["phase_errors"]} (this DQI) on the same shots')
for k, r in RES.items(): assert r.get('status') == 'PASS', (k, r)

ratios = {k: REF[k] / RES[k]['score'] for k in REF}
GM = math.prod(ratios.values()) ** (1 / 3)
print(f'\n{"task":10s}{"cost":>22s}{"reference / cost":>20s}')
for k in REF: print(f'{k:10s}{RES[k]["score"]:22,.2f}{ratios[k]:20.5f}')
print(f'{"score":10s}{"":22s}{GM:20.6f}   (geometric mean, default salt)')
for name, _ in CHEM[:-1]:
    g = (ratios['invsqrt'] * ratios['dqi'] * REF['dfthcsos'] / RES[name]['score']) ** (1 / 3)
    print(f'  same invsqrt + DQI with {name}: {g:.6f}')
r0, r1 = PAIR['4b572141'], PAIR['this DQI']
g0 = (ratios['invsqrt'] * REF['dqi'] / r0['score'] * ratios['dfthcsos']) ** (1 / 3); g1 = (ratios['invsqrt'] * REF['dqi'] / r1['score'] * ratios['dfthcsos']) ** (1 / 3)
print(f'  seed 777 (same shots for both DQIs): 4b572141 {g0:.6f}, this DQI {g1:.6f} ({g1 - g0:+.6f})')
print('  The default-salt draw of each file decides how many of its 102,400 shots hit an inherited decoder failure; '
      'each failed shot costs about 0.05.')

OUT = '/kaggle/working/submission.zip'
with zipfile.ZipFile(OUT, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    z.write(f'{SUB}/invsqrt.kmb', 'invsqrt.kmb'); z.write(f'{SUB}/dqi.kmb', 'dqi.kmb')
    for n in [f'angle_k_{k}.kmb' for k in range(15)] + ['submission.npz']: z.write(f'{SUB}/dfthcsos/{n}', f'dfthcsos/{n}')
with zipfile.ZipFile(OUT) as z: members = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
json.dump(dict(gm=GM, members=members, paired={k: {a: b for a, b in v.items() if a != 'shot_operation_counts'} for k, v in PAIR.items()}, verify={k: {a: b for a, b in v.items() if a not in ('shot_operation_counts', 'angle_words')} for k, v in RES.items()}),
          open('/kaggle/working/receipt.json', 'w'), indent=1, default=str)
log(f'READY submission.zip {os.path.getsize(OUT) / 2**20:.1f} MiB; score {GM:.6f} with the official verifiers (default salt)')
shutil.rmtree(WORK, ignore_errors=True)