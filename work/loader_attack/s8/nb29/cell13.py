# --- New in version 29: how the two special columns of loader 14 were solved (numbers from our GPU logs) ---
# Per column: a list of solved groups of 15 banks grows on the GPU; at each check the disjoint triples of groups that already
# satisfy an odd bank are tried, each with a GPU search for group 4 and, if one is found, for group 5 (the last 15 banks).
import json
import matplotlib.pyplot as plt
SURF, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
BLUE, AQUA, ORANGE, LIGHT = '#2a78d6', '#1baf9d', '#e07b39', '#c3c2b7'
EV = json.loads('{"6":{"starts":[0.0,6.7383],"checks":[[0.0,0,0,0],[2.0003,1945,1014,1],[3.7069,3300,4953,2],[4.3797,3700,6889,3],[5.8219,4100,9290,5],[6.0725,4100,9290,5],[6.7386,4447,11739,6],[7.4056,4447,11739,6]],"tries":[[2.0003,2.2506,4,0],[3.7069,3.9569,4,0],[4.3797,4.6297,4,1],[4.6297,5.0536,5,0],[5.0536,5.3036,4,0],[5.8219,6.0722,4,0],[6.0725,6.3225,4,0],[6.7386,7.4053,4,0],[7.4056,8.0722,4,1],[8.0722,8.185,5,1]],"done":8.1853},"9":{"starts":[8.1853],"checks":[[8.1853,0,0,0],[12.32,3301,12973,1],[13.515,3701,18338,2],[15.2206,4501,32798,5]],"tries":[[12.32,12.9869,4,0],[13.515,14.1819,4,0],[15.2206,15.8875,4,1],[15.8875,15.8969,5,1]],"done":15.8969}}')       # hours since 17:26 UTC on 26 November; checks [h, groups, disjoint triples, matched]; tries [h0, h1, group, found]
COL = {'6': BLUE, '9': AQUA}
fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(13.2, 5.6), facecolor=SURF, gridspec_kw=dict(height_ratios=[2.1, 1], hspace=0.42))
for ax in (a1, a2):
    ax.set_facecolor(SURF)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(colors=INK2, length=0)
a1.grid(axis='y', color=GRID, lw=0.8); a1.set_axisbelow(True)
end = max((e['done'] or max([c[0] for c in e['checks']] + [t[1] for t in e['tries']])) for e in EV.values())
top = max(c[1] for e in EV.values() for c in e['checks'])
for c, e in EV.items():
    h = [x[0] for x in e['checks']]; n = [x[1] for x in e['checks']]
    a1.plot(h, n, color=COL[c], lw=2, marker='o', ms=5, mec=SURF, mew=1.5, label=f'column {c}: groups in the list (at each check)')
    a1.axvspan(e['starts'][0], e['done'] or end, color=COL[c], alpha=0.06, lw=0, zorder=0)
    last = e['checks'][-1]
    lab = f"column {c}: {last[1]:,} groups, {last[2]:,} disjoint triples,\n{last[3]} with a matched odd bank" + (f"; solved after {e['done'] - e['starts'][0]:.1f} h" if e['done'] else ' (running)')
    a1.text(e['starts'][0] + 0.12, top * 1.13, lab, fontsize=8.6, color=INK2, va='top')
ch = EV['6']['starts'][1] if len(EV['6']['starts']) > 1 else None
if ch:
    for ax in (a1, a2): ax.axvline(ch, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    a1.text(ch - 0.08, top * 0.50, 'group 4 and group 5 searches:\n15 and 25 min until here, then 40 min', fontsize=8.6, color=INK, ha='right', va='center')
a1.set_ylim(0, top * 1.18); a1.set_ylabel('solved groups', fontsize=9.6, color=INK2)
a1.legend(loc='upper left', bbox_to_anchor=(0, 0.80), frameon=False, fontsize=8.8, labelcolor=INK2)
a1.set_title('Loader 14: special column 6, then column 9 (two corrections each)', loc='left', fontsize=11.5, fontweight='bold', color=INK, pad=12)
STY = {(4, 0): (LIGHT, 'group 4 search: nothing'), (4, 1): (BLUE, 'group 4 search: found'), (5, 0): ('#f3cfb4', 'group 5 search: nothing'), (5, 1): (ORANGE, 'group 5 search: found, column solved')}
seen = set()
for y, (c, e) in enumerate(sorted(EV.items(), reverse=True)):
    for h0, h1, g, f in e['tries']:
        col, lab = STY[(g, f)]
        a2.barh(y, max(h1 - h0, 0.10), left=h0, height=0.56, color=col, edgecolor=SURF, lw=1.5 if h1 - h0 > 0.2 else 0, label=None if (g, f) in seen else lab); seen.add((g, f))   # at least 6 min wide, so a short search stays visible
    if e['done']: a2.text(max(t[0] + max(t[1] - t[0], 0.10) for t in e['tries']) + 0.12, y, f"solved ({e['done'] - e['starts'][0]:.1f} h)", fontsize=8.6, color=INK, va='center')
a2.set_yticks(range(len(EV))); a2.set_yticklabels([f'column {c}' for c in sorted(EV, reverse=True)], fontsize=9.4, color=INK2)
a2.set_ylim(-0.6, len(EV) - 0.4); a2.set_xlim(0, end + 1.6)
order = [k for k in [(4, 0), (4, 1), (5, 0), (5, 1)] if k in seen]
hs, ls = a2.get_legend_handles_labels(); hl = dict(zip(ls, hs))
a2.legend([hl[STY[k][1]] for k in order], [STY[k][1] for k in order], loc='upper center', bbox_to_anchor=(0.5, -0.38), ncol=4, frameon=False, fontsize=8.8, labelcolor=INK2)
a2.set_title('Every bar is one GPU search for group 4 or group 5 of a matched triple', loc='left', fontsize=10.5, fontweight='bold', color=INK, pad=8)
a2.set_xlabel('hours since the search started (17:26 UTC on 26 November; one GPU, shared with other work)', fontsize=9.6, color=INK2)
fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.17)
plt.show()
for c, e in sorted(EV.items()):
    n4 = [t for t in e['tries'] if t[2] == 4]; n5 = [t for t in e['tries'] if t[2] == 5]
    print(f"column {c}: {len(n4)} group-4 searches ({sum(t[3] for t in n4)} found a group), {len(n5)} group-5 searches ({sum(t[3] for t in n5)} found), "
          + (f"solved after {e['done'] - e['starts'][0]:.1f} h" if e['done'] else 'still running'))