# --- Since version 25: how close the two errors now sit to the 20 mHa limit, and where the lower lambda_eff comes from ---
# Version 23 numbers are from the official verifier on its table; this version's are read from the verifier run above.
import matplotlib.pyplot as plt
SURF, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
BLUE, LIGHT = '#2a78d6', '#c3c2b7'
m = RES['dfthcsos']['metrics']
V23 = dict(error_1=0.019999999880003252, error_2=0.019999999880829403, lam=46.91426586893913)
LAM_MARGIN = 46.9142658335698          # version 23 table moved onto the new margin only (official verifier)
lam_new = m['lambda_eff']
U = 1e-11
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 3.5), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.42))
for ax in (a1, a2):
    ax.set_facecolor(SURF)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(colors=INK2, length=0)
# left: distance of each error from the limit
a1.axvspan(0, 0.15, color='#f3d9c9', zorder=0)
a1.axvline(0, color=INK, lw=1.2)
for y, k in zip((1, 0), ('error_1', 'error_2')):
    d0, d1 = (0.02 - V23[k]) / U, (0.02 - m[k]) / U
    a1.annotate('', xy=(d1 + 0.25, y), xytext=(d0 - 0.25, y), arrowprops=dict(arrowstyle='->', color=LIGHT, lw=1.6))
    a1.scatter([d0], [y], s=70, color=SURF, edgecolor=MUTED, lw=1.8, zorder=3)
    a1.scatter([d1], [y], s=80, color=BLUE, edgecolor=SURF, lw=1.5, zorder=4)
    a1.text(d0, y + 0.22, f'{d0:.2f}', ha='center', va='bottom', fontsize=9, color=INK2)
    a1.text(d1, y + 0.22, f'{d1:.2f}', ha='center', va='bottom', fontsize=9.5, color=INK, fontweight='bold')
a1.set_yticks([1, 0]); a1.set_yticklabels(['error_1', 'error_2'], fontsize=10, color=INK)
a1.set_xlim(-0.4, 13.5); a1.set_ylim(-0.6, 1.75); a1.grid(axis='x', color=GRID, lw=0.8); a1.set_axisbelow(True)
a1.set_xlabel('distance below the 20 mHa limit, in units of 1e-11 Ha', fontsize=9.6, color=INK2)
a1.text(0.2, -0.5, 'shaded: the largest difference we saw between the\nKaggle verifier and ours (1.5e-12)', fontsize=8.4, color=INK2, va='bottom')
a1.scatter([], [], s=70, color=SURF, edgecolor=MUTED, lw=1.8, label='version 23'); a1.scatter([], [], s=80, color=BLUE, label='this version')
a1.legend(loc='upper right', frameon=False, fontsize=9, labelcolor=INK2, ncol=2, bbox_to_anchor=(1.0, 1.12))
a1.set_title('Both errors now sit 4e-11 below the 20 mHa limit', loc='left', fontsize=11.5, fontweight='bold', color=INK, pad=22)
# right: the lambda_eff gain, split by cause (waterfall)
parts = [('error margin\n1.2e-10 -> 4e-11', (V23['lam'] - LAM_MARGIN) / 1e-8),
         ('releases, Newton steps\nand small restarts', (LAM_MARGIN - lam_new) / 1e-8)]
tot = sum(v for _, v in parts)
left = 0
for y, (lab, v) in zip((2, 1), parts):
    a2.barh([y], [v], left=left, height=0.5, color='#7fb0ea', edgecolor=SURF, lw=2)
    a2.text(left + v + 0.15, y, f'-{v:.2f}e-8', ha='left', va='center', fontsize=9.5, color=INK2)
    left += v
a2.barh([0], [tot], height=0.5, color=BLUE, edgecolor=SURF, lw=2)
a2.text(tot + 0.15, 0, f'-{tot:.2f}e-8', ha='left', va='center', fontsize=10.5, color=INK, fontweight='bold')
a2.set_yticks([2, 1, 0]); a2.set_yticklabels([p[0] for p in parts] + ['total'], fontsize=9.5, color=INK)
a2.set_xlim(0, tot * 1.3); a2.set_ylim(-0.6, 2.6)
a2.grid(axis='x', color=GRID, lw=0.8); a2.set_axisbelow(True)
a2.set_xlabel('lower lambda_eff than version 23, in units of 1e-8', fontsize=9.6, color=INK2)
gain = 33.25737 * (V23['lam'] / lam_new - 1) / 3
a2.set_title(f'lambda_eff {lam_new:.9f}: score +{gain:.1e}', loc='left', fontsize=11.5, fontweight='bold', color=INK, pad=22)
fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.17)
plt.show()
print(f"lambda_eff {V23['lam']:.11f} -> {lam_new:.11f} ({lam_new - V23['lam']:+.2e}); error_1 {m['error_1']:.15f}, error_2 {m['error_2']:.15f}")
print(f'score change from the weights alone: +{gain:.2e}; the shorter loaders 4 (version 27) and 14 (version 29) add about +0.00169 each, the invsqrt of version 28 about +0.028')