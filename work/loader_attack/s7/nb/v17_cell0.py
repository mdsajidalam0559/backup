# Headline figure. The numbers were measured offline (official verifiers, our GPU searches); the cells below rebuild
# every file from the public inputs and our packed loaders, and run the official verifiers.
import json
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

SURF, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4'
GREEN, GOOD, LIGHT = '#008300', '#0ca30c', '#c3c2b7'


def _clean(ax, unit=True):
    ax.set_facecolor('none')
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    if unit: ax.set_xlim(0, 1); ax.set_ylim(0, 1)


def _panel(fig, cell, title, sub, top=0.78):
    axc = fig.add_subplot(cell); _clean(axc)
    axc.text(0, 1.0, title, fontsize=12.4, fontweight='bold', color=INK, va='top', ha='left')
    axc.text(0, 0.925, sub, fontsize=9.3, color=INK2, va='top', ha='left', linespacing=1.4)
    return axc, axc.inset_axes([0, 0, 1, top])


def _tile(ax, label, value, sub, mark=False):
    _clean(ax)
    ax.add_patch(FancyBboxPatch((0.012, 0.04), 0.976, 0.92, boxstyle='round,pad=0,rounding_size=0.05', fc='#ffffff', ec=GRID, lw=1.0))
    ax.text(0.07, 0.80, label, fontsize=9.8, color=INK2, va='center', ha='left')
    ax.text(0.07, 0.51, value, fontsize=23, fontweight='bold', color=INK, va='center', ha='left')
    if mark:
        ax.scatter([0.89], [0.53], s=360, color=GOOD, zorder=3)
        ax.text(0.89, 0.525, '✓', fontsize=13.5, color='#ffffff', ha='center', va='center', zorder=4, fontweight='bold')
    ax.text(0.07, 0.19, sub, fontsize=8.8, color=INK2, va='center', ha='left', linespacing=1.3)


def _mix(c, t):
    a = np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float); b = np.array([int(SURF[i:i + 2], 16) for i in (1, 3, 5)], float)
    return (a * t + b * (1 - t)) / 255


def draw(D):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.6, 'axes.unicode_minus': False})
    fig = plt.figure(figsize=(13.2, 19.6), dpi=125, facecolor=SURF)
    gs = fig.add_gridspec(6, 12, height_ratios=[0.50, 1.62, 1.42, 1.12, 0.98, 0.86], hspace=0.23, wspace=1.0, left=0.035, right=0.975, top=0.987, bottom=0.018)
    lb = D.get('lb'); pub, new = np.array(D['tof_pub']), np.array(D['tof_new'])
    # --- row 0: tiles
    _tile(fig.add_subplot(gs[0, 0:3]), 'Public LB (this notebook)', f'{lb:.5f}' if lb else 'pending', f"previous version: {D['lb_prev']:.5f}" + (f"  ({lb - D['lb_prev']:+.5f})" if lb else ''), mark=bool(lb))
    _tile(fig.add_subplot(gs[0, 3:6]), 'Chemistry Toffoli count', f"{D['T'][1]:,}", f"{D['T'][0]:,} with the public loaders\n(2 x {int(new.sum()):,} + 6,500; official verifier)")
    _tile(fig.add_subplot(gs[0, 6:9]), 'Loaders rewritten', f'{int((pub != new).sum())} of 15', D['tile3'])
    _tile(fig.add_subplot(gs[0, 9:12]), 'lambda_eff', f"{D['lam']:.6f}", D['tile4'])
    # --- row 1 left: Toffolis removed per loader
    axc, ax = _panel(fig, gs[1, 0:5], 'Toffolis per loader, public against ours', 'maoxin123\'s public loaders (3,357 per pass) against this notebook\n(' + f'{int(new.sum()):,}' + ' per pass). Unchanged loaders are in grey.', top=0.80)
    _clean(ax, unit=False); ax.set_xlim(195.5, 249); ax.set_ylim(14.7, -0.9)
    for x in (205, 215, 225, 235, 245): ax.axvline(x, color=GRID, lw=0.8, zorder=0, ymin=0.02, ymax=0.965); ax.text(x, -0.75, str(x), ha='center', va='center', fontsize=8.2, color=MUTED)
    for k in range(15):
        ch = pub[k] != new[k]; ax.text(203.2, k, f'batch {k}', ha='right', va='center', fontsize=8.6, color=INK if ch else INK2, fontweight='bold' if ch else 'normal')
        if ch:
            ax.plot([new[k], pub[k]], [k, k], color=BLUE, lw=2.0, zorder=2, solid_capstyle='round')
            ax.scatter([pub[k]], [k], s=44, color=SURF, edgecolor=MUTED, linewidth=1.6, zorder=3); ax.scatter([new[k]], [k], s=52, color=BLUE, edgecolor=SURF, linewidth=1.2, zorder=4)
            ax.text(pub[k] + 1.3, k, f'{pub[k]} → {new[k]}', ha='left', va='center', fontsize=8.8, color=INK, fontweight='bold')
        else:
            ax.scatter([pub[k]], [k], s=44, color=LIGHT, edgecolor=SURF, linewidth=1.2, zorder=3); ax.text(pub[k] + (1.3 if pub[k] < 240 else -1.3), k, f'{pub[k]}', ha='left' if pub[k] < 240 else 'right', va='center', fontsize=8.4, color=MUTED)
    # --- row 1 right: dimensions per block
    axc, ax = _panel(fig, gs[1, 5:12], 'What the products must span: fewer dimensions, fewer products', 'On 14 of the 16 low columns a word product covers 2 dimensions of (outputs x low columns).\nThe outputs are solved in three blocks. Products = half the dimensions, plus the special columns.', top=0.79)
    _clean(ax, unit=False); ax.set_xlim(-3, 330); ax.set_ylim(6.75, -0.55); cols = [BLUE, ORANGE, AQUA]
    for i, (lab, v) in enumerate(D['dims']):
        y = i + 0.25 * (i // 2); x = 0; ours = 'ours' in lab
        ax.text(0, y - 0.38, lab, ha='left', va='center', fontsize=8.8, color=INK if ours else INK2, fontweight='bold' if ours else 'normal')
        for b, w in enumerate(v):
            ax.add_patch(FancyBboxPatch((x + 0.8, y - 0.19), w - 1.6, 0.36, boxstyle='round,pad=0,rounding_size=1.6', fc=cols[b], ec='none', mutation_aspect=0.06))
            ax.text(x + w / 2, y - 0.01, str(w), ha='center', va='center', fontsize=9.6, color='#ffffff', fontweight='bold'); x += w
        ax.text(x + 4, y, f'{sum(v)}' + (f'  ({sum(v) - sum(D["dims"][i - 1][1]):+d})' if ours else ''), ha='left', va='center', fontsize=10.4, color=INK, fontweight='bold' if ours else 'normal')
    for b in range(3): ax.add_patch(Rectangle((b * 62, 6.28), 8, 0.26, fc=cols[b], ec='none')); ax.text(b * 62 + 11, 6.41, f'block {b + 1}', ha='left', va='center', fontsize=8.8, color=INK2)
    # --- row 2: mask matrix of one loader
    N = D['l3']; nP = len(N['mask']); ne = sum(N['early'])
    axc, ax = _panel(fig, gs[2, :], f"One real loader (batch {N['k']}): which of its {nP} products feed which of the 24 outputs", 'Every column is one Toffoli, every row one output (in the basis of the three blocks). Solid: products that build a block. Pale: products of an earlier block that are\n' + f'reused, free of charge, to make the later blocks easier. Black marks on top: the {ne} products that run first ({ne - sum(N["rank1"])} that see the bank combination λ, {sum(N["rank1"])} that repair column 14).', top=0.79)
    _clean(ax); M = np.array([[int(c) for c in format(int(h, 16), '024b')] for h in N['mask']]); kinds = np.array(N['kind']); gc = [BLUE, ORANGE, AQUA]
    img = np.ones((24, nP, 3)) * np.array([int(SURF[i:i + 2], 16) / 255 for i in (1, 3, 5)]); blk = np.repeat([0, 1, 2], 8)
    for p in range(nP):
        for o in range(24):
            if M[p, o]: img[o, p] = _mix(gc[kinds[p]], 1.0 if blk[o] == kinds[p] else 0.30)
    bx = ax.inset_axes([0.075, 0.10, 0.92, 0.84]); bx.imshow(img, aspect='auto', interpolation='nearest')
    for sp in bx.spines.values(): sp.set_color(GRID)
    for y in (7.5, 15.5): bx.axhline(y, color=INK2, lw=0.8)
    edges = np.nonzero(np.diff(kinds))[0] + 0.5
    for e in edges: bx.axvline(e, color=INK2, lw=0.8)
    for p in range(nP):
        if N['early'][p]: bx.add_patch(Rectangle((p - 0.36, -1.75), 0.72, 1.0, fc=INK, ec='none', clip_on=False))
    bx.set_xticks([]); bx.set_yticks([3.5, 11.5, 19.5]); bx.set_yticklabels(['block 1\n(8 outputs)', 'block 2\n(8 outputs)', 'block 3\n(8 outputs)'], fontsize=8.8, color=INK2); bx.tick_params(length=0)
    starts = np.concatenate([[-0.5], edges, [nP - 0.5]])
    for i in range(3): bx.text((starts[i] + starts[i + 1]) / 2, 25.2, f'{int((kinds == i).sum())} products', ha='center', va='center', fontsize=9.2, color=INK, clip_on=False)
    # --- row 3: ancillas over time
    axc, ax = _panel(fig, gs[3, :], 'New: 83 cached functions on 82 ancillas', 'Only the early products see λ, so one bank function is needed early only and another one late only. They share an ancilla, and the ancilla that becomes free holds a ninth\nmixed function. That removes the four corrections of column 7, which is two products: 83 + 132 = 215 Toffolis instead of 82 + 134 = 216.', top=0.70)
    _clean(ax, unit=False); ax.set_xlim(-25, 107); ax.set_ylim(5.75, -0.75); T0, T1, T2, T3, T4 = 0, 18, 33, 42, 86
    for x0, x1, lab, cnt in ((T0, T1, 'compute functions', '82'), (T1, T2, 'early products', str(ne)), (T2, T3, 'swap', '1'), (T3, T4, 'late products', str(nP - ne)), (T4, 100, 'measure away', '0')):
        ax.text((x0 + x1) / 2, -0.52, lab, ha='center', va='center', fontsize=9.2, color=INK2); ax.text((x0 + x1) / 2, 5.48, cnt, ha='center', va='center', fontsize=11, color=INK, fontweight='bold')
        ax.axvline(x1, ymin=0.10, ymax=0.90, color=GRID, lw=0.9, zorder=0)
    ax.text(-1.2, 5.48, 'Toffolis', ha='right', va='center', fontsize=9.2, color=INK2); ax.text(100.6, 5.48, '= 215', ha='left', va='center', fontsize=11, color=INK, fontweight='bold', clip_on=False)
    def bar(x0, x1, y, h, c, txt, dark=False): ax.add_patch(FancyBboxPatch((x0 + 0.25, y), x1 - x0 - 0.5, h, boxstyle='round,pad=0,rounding_size=0.55', fc=c, ec='none', mutation_aspect=0.16)); ax.text((x0 + x1) / 2, y + h / 2, txt, ha='center', va='center', fontsize=9.0, color=INK if dark else '#ffffff')
    for y, h, n, lab in ((0.0, 1.35, 66, 'bank functions'), (1.55, 0.85, 1, 'shared'), (2.6, 0.75, 6, 'low functions'), (3.55, 1.25, 9, 'mixed functions')): ax.text(-1.2, y + h / 2, f'{n} ancilla{"s" if n > 1 else ""}, {lab}', ha='right', va='center', fontsize=9.2, color=INK2)
    bar(2, 98, 0.0, 1.35, BLUE, '66 bank functions that both kinds of products use'); bar(6, 36, 1.55, 0.85, '#1c5cab', 'e1: only for the early products'); bar(38.5, 96, 1.55, 0.85, ORANGE, 'e3: only for the late products'); bar(8, 94, 2.6, 0.75, AQUA, 'functions of the low bits'); bar(11, 92, 3.55, 1.25, YELLOW, 'column 7: five functions, six groups of banks   ·   column 14: four functions, five groups', dark=True)
    # --- row 4: bank groups
    nx = {x: sum(bin(c).count('1') > 1 for c in N['cls'][x]) for x in ('7', '14')}
    axc, ax = _panel(fig, gs[4, :], 'The two special low columns: 76 banks in six groups (column 7) and five groups (column 14)', f"Inside a group, every product gets one constant shift per column. A bank may also belong to the XOR of three or five groups ({nx['7']} banks in column 7, {nx['14']} in column 14,\ndrawn as stripes). Once the other groups are solved, its equations stay linear in the last one, so the last groups have up to sixteen choices per bank.", top=0.66)
    _clean(ax, unit=False); ax.set_xlim(-7.5, 77); ax.set_ylim(2.75, -0.2); g6 = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
    for r, x in enumerate(('7', '14')):
        y = r * 1.28; ax.text(-0.8, y + 0.40, f'column {x}', ha='right', va='center', fontsize=9.2, color=INK2)
        for bk, c in enumerate(N['cls'][x]):
            gl = [g for g in range(6) if c >> g & 1]
            for q, g in enumerate(gl): ax.add_patch(Rectangle((bk + 0.07, y + q * 0.8 / len(gl)), 0.86, 0.8 / len(gl) - (0.035 if len(gl) > 1 else 0), fc=g6[g], ec='none'))
    for q in range(6): ax.add_patch(Rectangle((q * 9, 2.48), 1.4, 0.22, fc=g6[q], ec='none')); ax.text(q * 9 + 1.9, 2.59, f'group {q + 1}', ha='left', va='center', fontsize=8.6, color=INK2)
    ax.text(76, 2.59, 'banks 0 to 75', ha='right', va='center', fontsize=8.6, color=MUTED)
    # --- row 5: why it works
    axc, ax = _panel(fig, gs[5, :], 'Why it became possible: plant low-rank elements before searching', 'Block 1 (8 outputs, 89 dimensions): the most whole products one 150-second GPU search found. A rank-3 element of the orthogonal space does not constrain one mask in\neight, so planting four of them in one 8-dimensional output space lifts the search over the 44 products it needs (ten of its solutions passed an independent check).', top=0.62)
    _clean(ax, unit=False); ax.set_xlim(-14, 56); ax.set_ylim(2.75, -0.55); L = D['lines']
    ax.plot([D['need']] * 2, [-0.45, 2.5], color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=1); ax.text(D['need'] + 0.4, -0.42, f"needed: {D['need']}", fontsize=9.0, color=INK2, ha='left', va='center')
    for i, (lab, v) in enumerate(L):
        ok = v >= D['need']; ax.add_patch(FancyBboxPatch((0.0, i - 0.27), v, 0.54, boxstyle='round,pad=0,rounding_size=0.25', fc=BLUE if ok else LIGHT, ec='none', mutation_aspect=1.0))
        ax.text(-0.6, i, lab, ha='right', va='center', fontsize=9.4, color=INK if ok else INK2, fontweight='bold' if ok else 'normal'); ax.text(v + 0.5, i, str(v), ha='left', va='center', fontsize=10.2, color=INK, fontweight='bold')
    return fig

D = json.loads(r"""{"lb_prev":33.21011,"tof_pub":[245,240,217,217,217,240,217,240,211,217,217,240,217,211,211],"tof_new":[245,240,215,215,215,240,215,240,209,215,215,240,215,209,205],"T":[13214,13166],"lam":46.91432538757801,"tile3":"seven loaders: 215 (217 public)\nbatches 8, 13, 14: 209, 209, 205 (211)","tile4":"our refit of ozertuu's public weights\n(previous version: 46.914326)","dims":[["seven loaders with 24 outputs, public (maoxin123)",[78,78,106]],["seven loaders with 24 outputs, ours",[89,88,83]],["batches 8 and 13 (23 outputs), public (maoxin123)",[78,78,94]],["batches 8 and 13, ours",[89,76,83]],["batch 14 (23 outputs, with unused words), public (maoxin123)",[78,78,94]],["batch 14, ours",[71,87,83]]],"lines":[["no low-rank elements",31],["three rank-3 elements",41],["four rank-3 elements",46]],"need":44,"l3":{"k":4,"mask":["a0ee34","637d26","92487b","34f1d6","42b506","df7fd6","973432","07479f","20f7f4","f55ab0","e028b1","3530ab","15ff9e","06acf4","235346","f4449a","800b2f","1c92af","bff936","198d64","135ee0","f0da1b","d8d3be","8259dc","a2f88e","dc42ca","8daf5c","e78552","583f7e","3cc187","049d42","e5aed8","2d471c","24e577","1a8393","d673f0","02ab8c","957a38","177e6e","148751","187bee","620055","0c891c","e12df5","cda507","00f3fc","00b5cd","0044b0","0041fe","00048e","00cf2a","000790","00d4af","007232","00d740","008c09","004521","00d975","005ca5","002a29","003a89","009345","00d895","00f23a","00102e","00da7d","002808","00375c","009505","000171","008bd4","0087a1","001a40","0002b5","004093","00ff92","00c9e3","00dfa2","00bbf8","003c48","006b70","00c319","00a894","00f070","00e984","005155","00500b","005be0","0020e4","0022f3","0000e0","000082","000046","0000bf","0000cf","000045","00008a","000058","0000c9","000005","0000f2","0000dc","0000d8","00001d","0000b3","000053","00005d","000012","000090","0000aa","0000ef","000091","00009e","0000d1","000008","00001a","0000b2","000039","0000c3","0000cb","0000b4","0000dd","000034","0000da","00004d","00006f","000044","00001e","0000f6","000006","00007d","0000d6"],"kind":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2],"rank1":[0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"early":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"cls":{"7":[7,11,2,13,4,1,2,1,1,2,7,1,2,2,2,14,8,1,1,8,2,8,4,11,41,1,7,7,8,49,28,7,2,2,56,11,4,35,8,49,22,22,28,2,7,32,8,56,56,1,16,16,38,37,35,22,1,21,2,2,7,25,13,13,16,1,4,4,7,1,1,19,2,47,1,22],"14":[13,2,13,14,1,2,1,2,2,1,4,28,13,11,11,13,4,26,31,1,7,14,7,4,26,4,16,8,7,1,21,2,4,19,25,2,1,16,7,2,8,2,1,2,2,31,13,4,4,2,1,13,13,1,1,4,4,2,1,22,11,2,2,26,1,1,22,1,1,7,7,25,2,1,14,19]},"lam":[0,0,0,0,0,1,0,0,0,0,1,0,1,0,0,0,1,0,1,1,1,0,0,1,0,0,1,1,1,0,0,1,1,1,1,0,0,1,1,0,1,1,1,1,0,0,0,0,1,0,1,0,1,1,0,0,1,0,1,1,1,0,1,0,1,0,1,1,1,0,1,0,0,1,1,1]},"lb":33.21179}""")
fig = draw(D)
plt.show()