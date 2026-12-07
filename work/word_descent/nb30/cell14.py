# --- New in version 30: which live words of batches 9 and 10 have new values, by how much, and what it does to lambda_eff ---
# Numbers from our runs (word descent, refit with the official model, official verifier); this cell only draws them.
import json
import numpy as np
import matplotlib.pyplot as plt
SURF, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
BLUE, LIGHT, DEADC = '#2a78d6', '#c3c2b7', '#ecebe6'
WD = json.loads('{"cnt":[[1,2,0,0,0,0,0,1,0,0,1,1,0,0,1,0,0,1,1,0,1,0,1,0,0,1,0,0,0,0,2,1,0,1,1,1,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,2,0,0,0,1,0,1,0,0,0,0,1,0,0,0,0,1,1,0,0],[2,2,2,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,0,0,1,0,0,0,1,1,1,0,0,0,0,0,0,0,1,1,1,1,0,1,0,0,2,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0,1,0,2,0,0,0,0,0,0],[3,1,2,1,0,1,0,1,0,0,0,1,0,0,0,1,0,2,1,0,0,0,1,0,0,1,0,0,0,0,1,0,1,0,0,2,1,1,0,0,0,1,0,0,0,1,1,0,0,0,0,1,1,0,1,1,0,2,1,0,0,0,1,0,1,0,0,0,1,0,1,0,1,1,2,1,0],[3,2,2,4,3,1,0,0,1,1,1,0,0,1,0,1,0,1,1,0,0,0,1,1,0,0,0,0,2,1,1,1,1,2,0,2,1,0,0,0,0,0,0,1,2,1,1,0,2,1,0,0,1,0,1,0,1,2,0,0,0,0,0,0,1,0,0,1,1,0,1,0,0,0,2,0,0],[3,1,0,1,2,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,1,1,0,0,1,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,1,0],[1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[1,1,0,1,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[1,1,2,1,0,0,0,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,1,0,0,0,0,0,0,0,1,0,3,1,0,1,0,0,0,0],[2,1,3,3,1,0,0,1,1,0,0,0,1,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0,0,1,0,0,0,0,0,1,1,1,0,2,1,0,0,0,0,0,0,0,1,0,1,0,0,1,0,0,0,0,0,0,0,0,1,3,2,0,1,2,1,0,0],[2,1,0,0,1,0,0,1,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,1,0,0,0,1,0,0,0,0,0,0,0,0,1,0,2,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,1,0,0,0,0,0]],"dead":[[0,0,0,0,1,0,0,1,0,1,0,0,0,0,0,0,2,0,0,1,0,0,1,1,1,1,2,0,0,1,0,0,0,0,0,0,0,0,1,0,0,1,0,0,0,0,1,0,0,0,0,0,1,0,1,0,1,0,0,1,1,1,1,1,0,0,0,0,0,0,0,0,0,1,0,1,0],[0,0,0,0,0,1,0,1,2,0,0,0,0,0,1,0,3,2,1,1,1,0,1,1,0,1,0,1,2,0,0,1,1,1,0,2,0,1,0,1,0,1,0,0,1,0,1,2,1,3,0,1,1,1,0,0,0,1,0,1,2,2,1,3,2,4,0,5,2,1,2,0,3,0,0,1,1],[0,0,0,0,0,0,0,1,1,1,0,0,0,0,1,0,2,1,1,1,0,0,2,2,1,1,2,0,0,1,0,0,0,0,0,1,0,0,1,0,0,1,1,0,3,2,2,2,1,2,4,1,1,0,0,0,1,0,0,1,1,1,2,2,2,3,0,1,0,0,1,0,2,2,0,2,1],[0,1,0,0,0,1,0,0,0,0,0,0,0,0,1,0,1,0,0,1,0,0,0,0,0,0,1,0,0,1,0,1,0,0,0,1,1,0,0,0,0,0,4,0,0,0,0,3,1,1,0,0,0,1,0,2,0,0,0,2,2,1,2,5,1,3,2,5,1,1,0,0,1,1,0,0,0],[0,0,0,1,1,1,0,0,0,1,0,0,1,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,1,0,0,1,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,2,0],[0,0,0,0,1,1,0,0,0,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0],[0,0,0,0,0,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0,1,0,0,1,0,0,2,1,1,0,1,0,1,0,0,1,0,0,1,0,0,1,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,1,0,1,0],[0,0,0,1,1,1,1,1,4,1,1,2,1,0,0,0,0,0,0,0,0,3,2,0,1,1,2,0,2,0,0,0,0,0,1,1,0,1,1,0,1,1,0,1,0,1,0,0,0,0,0,0,1,2,2,2,2,2,0,1,1,0,0,0,0,0,0,0,1,1,0,0,1,0,2,1,0],[0,1,0,0,0,0,0,0,0,1,2,0,2,0,1,1,0,2,0,0,1,0,1,0,1,0,2,2,1,0,1,0,1,0,0,3,0,0,1,0,0,1,1,0,1,0,1,0,0,1,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,1,2,1,0,1,0],[0,0,1,0,0,0,0,0,0,0,0,1,1,3,4,0,0,1,4,3,0,1,2,0,2,1,1,0,2,1,4,2,3,1,2,1,1,1,0,1,0,0,0,0,1,0,0,0,0,0,0,2,1,2,0,0,0,0,0,0,3,3,0,0,0,2,1,2,2,1,1,1,0,2,2,1,0]],"steps":{"-12":2,"-10":1,"-8":6,"-6":4,"-4":45,"-2":78,"2":84,"4":24,"6":5,"8":5,"12":2,"16":1},"lam":[["version 29",46.914265624],["closed-form estimate",46.911984624],["version 30 (refitted)",46.91298739516219]],"nlive":257}')        # cnt[rotation][bank]: new live words; dead[rotation][bank]: dead words; steps: {step: count}; lam: stages
cnt, dead = np.array(WD['cnt']), np.array(WD['dead'])
fig = plt.figure(figsize=(13.2, 6.4), facecolor=SURF)
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1.35, 1], hspace=0.62, wspace=0.22)
def clean(ax):
    ax.set_facecolor(SURF)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(colors=INK2, length=0, labelsize=8.6)
# 1: map of the new live words (rows: the ten rotations of batches 9 and 10, columns: the 77 banks of 16 addresses)
ax = fig.add_subplot(gs[0, :]); clean(ax)
img = np.ones(cnt.shape + (3,))
c0 = np.array([0xfc, 0xfc, 0xfb]) / 255; c1 = np.array([0x2a, 0x78, 0xd6]) / 255; cd = np.array([0xd9, 0xd7, 0xcf]) / 255
mx = max(1, cnt.max())
for r in range(cnt.shape[0]):
    for b in range(cnt.shape[1]):
        img[r, b] = cd if (dead[r, b] == 16 and cnt[r, b] == 0) else c0 + (c1 - c0) * (0.18 + 0.82 * cnt[r, b] / mx if cnt[r, b] else 0)
ax.imshow(img, aspect='auto', interpolation='nearest')
ax.set_yticks(range(cnt.shape[0])); ax.set_yticklabels([f'batch {9 + r // 5}, rotation {r % 5}' for r in range(cnt.shape[0])])
ax.set_xticks([0, 19, 38, 57, 76]); ax.set_xticklabels(['bank 0', '19', '38', '57', '76'])
for r in range(cnt.shape[0]): ax.text(77.6, r, f"{int(cnt[r].sum())}", va='center', fontsize=8.6, color=INK, fontweight='bold')
ax.text(77.6, -1.0, 'new', fontsize=8.4, color=INK2, va='center')
ax.set_xlim(-0.5, 79.5)
ax.set_title(f"{int(cnt.sum())} live words of batches 9 and 10 get new values (blue: how many of the 16 addresses of a bank; grey: all dead)",
             loc='left', fontsize=11.2, fontweight='bold', color=INK, pad=10)
# 2: step sizes (a word is an angle in units of pi/64)
ax = fig.add_subplot(gs[1, 0]); clean(ax); ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
st = sorted((int(k), v) for k, v in WD['steps'].items())
ax.bar([k for k, _ in st], [v for _, v in st], width=0.8, color=BLUE, edgecolor=SURF, lw=1.5)
for k, v in st: ax.text(k, v, f'{v}', ha='center', va='bottom', fontsize=8.4, color=INK2)
ax.set_xticks([k for k, _ in st]); ax.set_xticklabels([f'{k:+d}' for k, _ in st])
ax.set_xlabel('change of the word (units of pi/64 in the rotation angle)', fontsize=9.2, color=INK2)
ax.set_title('Every move keeps the bit relations the loaders are built on', loc='left', fontsize=10.5, fontweight='bold', color=INK, pad=8)
# 3: lambda_eff, the official value of each table
ax = fig.add_subplot(gs[1, 1]); clean(ax)
lab = [s[0] for s in WD['lam']]; val = [s[1] for s in WD['lam']]; y = np.arange(len(val))[::-1]
lo = min(val) - 0.4 * (max(val) - min(val)); ax.set_xlim(lo, max(val) + 0.25 * (max(val) - min(val)))
for yy, v, l, i in zip(y, val, lab, range(len(val))):
    ax.plot([lo, v], [yy, yy], color=LIGHT if i < len(val) - 1 else BLUE, lw=2.2, solid_capstyle='round')
    ax.plot(v, yy, 'o', ms=8, color=LIGHT if i < len(val) - 1 else BLUE, mec=SURF, mew=2)
    ax.text(v + 0.02 * (max(val) - min(val)), yy + 0.22, f'{v:.6f}', fontsize=9, color=INK, va='bottom')
ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=8.8); ax.set_xticks([]); ax.set_ylim(-0.7, len(val) - 0.3)
ax.set_title('lambda_eff (lower is better), official model', loc='left', fontsize=10.5, fontweight='bold', color=INK, pad=8)
fig.subplots_adjust(left=0.13, right=0.98, top=0.92, bottom=0.11)
plt.show()
d = WD['lam'][-1][1] - WD['lam'][0][1]
print(f"lambda_eff {WD['lam'][0][1]:.9f} -> {WD['lam'][-1][1]:.9f} ({d:+.6f}); the chemistry cost falls by the same factor "
      f"({-d / WD['lam'][0][1] * 100:.4f} %), about {33.289 * (-d / WD['lam'][0][1]) / 3:+.5f} on the score")