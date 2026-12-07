# --- Setup: official verifiers + kickmix, and the public files this notebook combines (each found by its sha256) ---
#  * maoxin123's chemistry, version 4 (2026-11-24): 15 loaders (3,357 Toffolis per pass) and the table ec85d969.  Loaders
#    0 and 1 are used unchanged, thirteen are replaced by ours below; only dead words and the weights differ
#  * invsqrt bb676b95 (varianceofx's three-T phase edit of rithvikredrouthu's d2148a7c; the phase cell rebuilds the
#    parent d2148a7c from it and checks the parent's sha256)
#  * DQI 4b572141 (tonylica), which the DQI cell below rewrites in ten places
import glob, hashlib, io, json, lzma, base64, math, os, shutil, subprocess, sys, time, zipfile, zlib
import numpy as np

T0 = time.time()
def log(*a): print(f'[{(time.time() - T0) / 60:5.1f} min]', *a, flush=True)
def shab(b): return hashlib.sha256(b).hexdigest()

COMP = next(p for p in ['/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation',
                        '/kaggle/input/google-verifiable-quantum-circuit-compilation'] if os.path.isdir(p + '/verifiers'))
VER, KICK = COMP + '/verifiers', COMP + '/kickmix'
sys.path[:0] = [KICK, VER]
import kickmix as km

REF = {'invsqrt': 2076774.233715282, 'dqi': 24439463583672.93, 'dfthcsos': 3355599588.3155375}
PIN = {'invsqrt.kmb': 'bb676b95f94c923cc5482f6cd8d457ab5ff3e8180c8f7cfd2c9678335d0ba56b',
       'dqi.kmb': '4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52'}
PARENT = 'd2148a7cd7a4d0a004eca1e7b18f9fd1282df4ed3be4a9aa970842f9119fa307'     # rithvikredrouthu's invsqrt
LOADERS = {
 "dfthcsos/angle_k_0.kmb": "f2004c1f1d12f4a0028252aa3febd713856d246ff21134ca91a92348c4bf2994",
 "dfthcsos/angle_k_1.kmb": "55d06dd8ca615a9347d1f5e7f56995dbfc98271a9e7dcd41afcfa1471322e1ab",
 "dfthcsos/angle_k_2.kmb": "ad15e5f7a198103af1fba6af7f36048948395853464b5876191844c8f2c4a539",
 "dfthcsos/angle_k_3.kmb": "5ded23f357ebfa0ed1fe639f1cffd92d31957fb3845509d70abbb37c0bac5773",
 "dfthcsos/angle_k_4.kmb": "c083539bde81b2b88f377fde85ac3b1ded11d1b2bcda246c59ec6a80597205fd",
 "dfthcsos/angle_k_5.kmb": "6596b8f24e9fe2591ae5a9cfd63d3f4ed10d1b740cab1799b91eed55d1350da5",
 "dfthcsos/angle_k_6.kmb": "5ea8a2182ae7c70bb6b7f095970b9abe7dde84d8ca4c6940713a75a70655a0cd",
 "dfthcsos/angle_k_7.kmb": "f76cbba9b71e0f0601b2e906dd4c698438c1d8be7e65bb858c7f1626f3710c6e",
 "dfthcsos/angle_k_8.kmb": "227472385bffce8eb08c31ee93d635755901b29107bb32177885e1b7e212f898",
 "dfthcsos/angle_k_9.kmb": "62a3c1d1fb44df40a57df87b0907402fed4e581ec0dfe7f7647b92e75e0d4b3d",
 "dfthcsos/angle_k_10.kmb": "6821f925554fec08153670bcc9ff83dc893d8cde72003727139c754b4ebbbbd9",
 "dfthcsos/angle_k_11.kmb": "6d8ca06817049162d67d89aaf1ae0fd88acbb7ee984c4c28d222cd14e512ffda",
 "dfthcsos/angle_k_12.kmb": "ddde7ec28d025883a9a789f4d313696d61797f26ab20016033362736cdf8bc72",
 "dfthcsos/angle_k_13.kmb": "c58bdc6b0400373c0c42a31ce86b68477720080ae1f6b9324833996944e64e77",
 "dfthcsos/angle_k_14.kmb": "1fc47be8586097c1aaadddf12ac9d56d6c96a4aed6f6c230a8df26dcb8d15977"
}
TABLES = {'maoxin123': 'ec85d969811623b5b4c7e3fff26fef2151bafedaa9a4741cb978e56ff34fbba1'}
TABLE_NAMES = {'maoxin123': "maoxin123's table ec85d969"}
WORK = '/tmp/qcc17'; shutil.rmtree(WORK, ignore_errors=True)
SUB = WORK + '/submission'; os.makedirs(SUB + '/dfthcsos')
found = {}

def offer(name, data_fn, label):
    """Keep a member if its sha256 is one we pin (computed lazily, once per member)."""
    want = []
    if name in PIN and name not in found: want.append((name, PIN[name], f'{SUB}/{name}'))
    key = 'dfthcsos/' + name
    if name.startswith('angle_k_') and key in LOADERS and key not in found:
        want.append((key, LOADERS[key], f'{SUB}/dfthcsos/{name}'))
    if name == 'submission.npz':
        for t, h in TABLES.items():
            if 'table_' + t not in found: want.append(('table_' + t, h, f'{WORK}/table_{t}.npz'))
    if not want: return
    data = data_fn(); h = shab(data)
    for k, hh, dst in want:
        if h == hh:
            open(dst, 'wb').write(data); found[k] = label

for p in sorted(glob.glob('/kaggle/input/**/*', recursive=True)):
    if not os.path.isfile(p) or p.startswith(COMP): continue
    base = os.path.basename(p).replace('dfthcsos__', '')
    if base.endswith(('.zip', '.pack')):
        try: z = zipfile.ZipFile(p)
        except zipfile.BadZipFile: continue
        for n in z.namelist():
            offer(n.rsplit('/', 1)[-1], lambda z=z, n=n: z.read(n), f'{p}:{n}')
    elif base.endswith('.kmb') or base == 'submission.npz':
        offer(base, lambda p=p: open(p, 'rb').read(), p)

need = list(PIN) + list(LOADERS)
missing = [k for k in need if k not in found]
assert not missing, f'not found in the attached inputs: {missing}'
BASE_KEY = next((t for t in TABLES if 'table_' + t in found), None)
assert BASE_KEY, 'the table ec85d969 was not found in the attached inputs'
BASE, BASE_NAME = f'{WORK}/table_{BASE_KEY}.npz', TABLE_NAMES[BASE_KEY]
for k in ['invsqrt.kmb', 'dqi.kmb', 'dfthcsos/angle_k_0.kmb', 'dfthcsos/angle_k_14.kmb'] + ['table_' + t for t in TABLES if 'table_' + t in found]:
    log(f'{k:24s} <- {found[k]}')
os.makedirs(f'{WORK}/public_loaders')
for k in range(15): shutil.copy(f'{SUB}/dfthcsos/angle_k_{k}.kmb', f'{WORK}/public_loaders/angle_k_{k}.kmb')
log('all inputs found and pinned by sha256')