# --- DQI: tonylica's 4b572141 with thirteen gate rewrites (five public ones and eight of ours), pinned by sha256 ---
# A Toffoli-like gate can become a cheaper gate when one of its controls is implied by the others on the shots that
# reach it:
#  * evgendvorkin: CCZ q103 q54 q163 -> CZ q103 q54          (the end of a 17-bit zero test, run on half of the shots)
#  * ozertuu:      CCZ q63 q507 q204 if b49140 -> deleted    (its three controls were never 1 together)
#  * ours:         CCX a b t -> CX a t at positions 17-24 of a 24-bit zero test that runs on every shot
#  * logiclab:     CCX a b t -> CX a t at positions 13-15 of evgendvorkin's 17-bit zero test (DQI b183c793; position 15
#                  was first published by ozertuu).  New in this version, and the riskiest of all: see the figure below.
# The next cells measure how often each of these implications fails, and what that costs on a fresh draw.
EDITS = [
 ["evgendvorkin: CCZ q103 q54 q163 -> CZ q103 q54", "X q163\nCCZ q103 q54 q163\nX q54", "X q163\nCZ q103 q54\nX q54"],
 ["ozertuu: delete CCZ q63 q507 q204 if b49140", "CX q896 q507\nCCZ q63 q507 q204 if b49140\nCX q896 q507", "CX q896 q507\nCX q896 q507"],
 ["ours: zero-test chain position 17: CCX q7 q337 q83 -> CX q7 q83", "X q337\nCCX q7 q337 q83\nX q337", "X q337\nCX q7 q83\nX q337"],
 ["ours: zero-test chain position 18: CCX q83 q692 q26 -> CX q83 q26", "X q692\nCCX q83 q692 q26\nX q692", "X q692\nCX q83 q26\nX q692"],
 ["ours: zero-test chain position 19: CCX q26 q471 q219 -> CX q26 q219", "X q471\nCCX q26 q471 q219\nX q471", "X q471\nCX q26 q219\nX q471"],
 ["ours: zero-test chain position 20: CCX q219 q254 q189 -> CX q219 q189", "X q254\nCCX q219 q254 q189\nX q254", "X q254\nCX q219 q189\nX q254"],
 ["ours: zero-test chain position 21: CCX q189 q355 q179 -> CX q189 q179", "X q355\nCCX q189 q355 q179\nX q355", "X q355\nCX q189 q179\nX q355"],
 ["ours: zero-test chain position 22: CCX q179 q483 q85 -> CX q179 q85", "X q483\nCCX q179 q483 q85\nX q483", "X q483\nCX q179 q85\nX q483"],
 ["ours: zero-test chain position 23: CCX q85 q300 q188 -> CX q85 q188", "X q300\nCCX q85 q300 q188\nX q300", "X q300\nCX q85 q188\nX q300"],
 ["ours: zero-test chain position 24: CCX q188 q585 q78 -> CX q188 q78", "X q585\nCCX q188 q585 q78\nX q585", "X q585\nCX q188 q78\nX q585"],
 ["logiclab: 17-bit zero test position 13: CCX q131 q156 q103 -> CX q131 q103", "X q156\nCCX q131 q156 q103\nX q156", "X q156\nCX q131 q103\nX q156"],
 ["logiclab: 17-bit zero test position 14: CCX q103 q276 q210 -> CX q103 q210", "X q276\nCCX q103 q276 q210\nX q276", "X q276\nCX q103 q210\nX q276"],
 ["logiclab: 17-bit zero test position 15: CCX q210 q83 q103 -> CX q210 q103", "X q83\nCCX q210 q83 q103\nX q83", "X q83\nCX q210 q103\nX q83"],
]
DQI_SHA = 'b183c793b6b7c7a2a246b7756958cbdad943abc3350dcf0ff61c8857bb441e3d'
shutil.move(f'{SUB}/dqi.kmb', f'{WORK}/dqi_4b572141.kmb')
c = km.Circuit.from_file(f'{WORK}/dqi_4b572141.kmb', 'kmb'); buf = io.BytesIO(); c.to_file(buf, format='kmx'); del c
open(f'{WORK}/dqi_4b572141.kmx', 'wb').write(buf.getvalue())            # kept for the scan in the next cell
txt = buf.getvalue(); del buf
n_ccx, n_ccz = txt.count(b'\nCCX '), txt.count(b'\nCCZ ')
for label, old, new in EDITS:
    o, n = ('\n' + old + '\n').encode(), ('\n' + new + '\n').encode()
    assert txt.count(o) == 1, label                                       # every rewrite matches exactly one place
    txt = txt.replace(o, n, 1)
    print(f'  {label:62s} {old.splitlines()[1]:30s} -> {new.splitlines()[1] if len(new.splitlines()) == 3 else "(deleted)"}')
m_ccx, m_ccz = txt.count(b'\nCCX '), txt.count(b'\nCCZ ')
print(f'static Toffoli-like gates: CCX {n_ccx:,} -> {m_ccx:,}, CCZ {n_ccz:,} -> {m_ccz:,}')
open(f'{WORK}/dqi_edited.kmx', 'wb').write(txt); del txt
c = km.Circuit.from_file(f'{WORK}/dqi_edited.kmx', 'kmx'); buf = io.BytesIO(); c.to_file(buf, format='kmb'); os.remove(f'{WORK}/dqi_edited.kmx')
assert shab(buf.getvalue()) == DQI_SHA, 'edited DQI does not match the pinned sha256'
open(f'{SUB}/dqi.kmb', 'wb').write(buf.getvalue()); nq = c.num_qubits; del c, buf
log(f'dqi.kmb = 4b572141 with {len(EDITS)} rewrites, sha256 {DQI_SHA[:8]} (pinned), {nq} qubits')