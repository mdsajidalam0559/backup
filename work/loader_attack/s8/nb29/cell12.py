# --- Since version 27: how special column 3 of loader 4 was solved with two corrections (numbers from our GPU logs) ---
# Three lists of solved bank groups (each list fixes a different pair or triple of easy banks), then every disjoint triple of
# groups is tested for an odd bank that the three groups already satisfy; with one, the GPU solves groups 4 and 5.
import matplotlib.pyplot as plt
SURF, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
BLUE, AQUA, ORANGE, LIGHT = '#2a78d6', '#1baf9d', '#e07b39', '#c3c2b7'
# (start hour, end hour, groups at start, groups at end) of every run of a list; the lists run one after the other on one shared GPU
RUNS = {'A (easy banks 10, 14)': (BLUE, [(0, 2.0, 0, 160), (4.15, 6.15, 160, 200), (8.23, 10.23, 200, 211)], -34),
        'B (easy banks 21, 22)': (AQUA, [(2.0, 4.0, 0, 167), (6.15, 8.15, 167, 218), (10.23, 10.55, 218, 219)], 30),
        'C (easy banks 28, 38, 16)': (ORANGE, [(4.0, 4.15, 0, 200), (8.15, 8.23, 200, 300), (10.57, 12.33, 300, 900)], 0)}
END = 12.33
CHECKS = [('after 4.2 h', 527, 231, 0), ('after 8.2 h', 718, 555, 0), ('after 12.3 h', 1330, 1615, 1)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 3.7), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.30))
for ax in (a1, a2):
    ax.set_facecolor(SURF)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(colors=INK2, length=0); ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
for lab, (c, runs, dy) in RUNS.items():
    for i, (t0, t1, g0, g1) in enumerate(runs):
        a1.plot([t0, t1], [g0, g1], color=c, lw=2.6, solid_capstyle='round', label=lab if i == 0 else None)
        t2 = runs[i + 1][0] if i + 1 < len(runs) else END
        if t2 > t1: a1.plot([t1, t2], [g1, g1], color=c, lw=1.1, ls=(0, (1.5, 2.5)))
    a1.text(END + 0.15, runs[-1][3] + dy, f'{runs[-1][3]}', color=INK, fontsize=9.5, fontweight='bold', va='center')
a1.text(0.15, 940, 'thick: the list is running on the GPU; dotted: waiting', fontsize=8.4, color=INK2, va='top')
a1.axvspan(10.57, 12.33, color='#f6e7dc', zorder=0); a1.text(10.68, 760, 'only C\ngrows', fontsize=8.6, color=INK2, va='top')
a1.set_xlim(0, 13.6); a1.set_ylim(0, 980); a1.set_xlabel('hours since the search started (one GPU, shared)', fontsize=9.6, color=INK2)
a1.set_ylabel('solved groups in the list', fontsize=9.6, color=INK2)
a1.legend(loc='upper left', bbox_to_anchor=(0, 0.92), frameon=False, fontsize=8.8, labelcolor=INK2)
a1.set_title('Lists A and B stop growing; list C keeps finding groups', loc='left', fontsize=11.5, fontweight='bold', color=INK, pad=12)
xs = range(len(CHECKS))
a2.bar([i - 0.19 for i in xs], [c[1] for c in CHECKS], width=0.36, color=LIGHT, edgecolor=SURF, lw=2, label='groups in the three lists')
a2.bar([i + 0.19 for i in xs], [c[2] for c in CHECKS], width=0.36, color=BLUE, edgecolor=SURF, lw=2, label='disjoint triples of groups')
for i, (_, g, t, m) in enumerate(CHECKS):
    a2.text(i - 0.19, g + 30, f'{g:,}', ha='center', fontsize=8.8, color=INK2)
    a2.text(i + 0.19, t + 30, f'{t:,}', ha='center', fontsize=8.8, color=INK2)
a2.set_xticks(list(xs)); a2.set_xticklabels([f'{c[0]}\n' + ('odd bank 63 matched' if c[3] else 'no odd bank matched') for c in CHECKS], fontsize=9.2, color=INK2); a2.set_ylim(0, 2000)
lb = a2.get_xticklabels()[-1]; lb.set_color(INK); lb.set_fontweight('bold')
a2.legend(loc='upper left', frameon=False, fontsize=8.8, labelcolor=INK2)
a2.set_title('One triple with a matched odd bank was enough', loc='left', fontsize=11.5, fontweight='bold', color=INK, pad=12)
fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.20)
plt.show()
print('then: group 4 (15 banks) in 20 minutes, group 5 (the last 15 banks) in 2 minutes, all 76 banks satisfy their class')