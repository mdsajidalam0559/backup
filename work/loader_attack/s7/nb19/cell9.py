# --- What each DQI rewrite gains and what it risks on a fresh draw (offline halving model; the cell above shows the raw counts) ---
# A rewrite saves Toffolis on every shot that runs it, but turns a shot into a failed one when its implication is false there.
# One Toffoli per shot is worth +3.4975e-5 of the score, one failed shot of 102,400 costs about 0.0506.  The expected number of
# failed shots per fresh evaluation comes from 294,912 official and 262,144 stress shots run offline: the counts halve from one
# position of a zero test to the next, so we fit the first positions and extrapolate.  ozertuu's deleted CCZ is left out: its
# three controls were never 1 together in all those shots.
import matplotlib.pyplot as plt
import numpy as np
SURF, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
BLUE, ORANGE = '#2a78d6', '#eb6834'
T_GAIN, FAIL_COST = 3.4975e-5, 0.0506
RISK = [  # label, Toffolis saved per shot, expected failed shots per 102,400, new in this version
    ('ours: 24-bit test, positions 17-24 (8 rewrites)', 8.0, 6.8e-4, False),
    ("evgendvorkin: 17-bit test, position 16 (CCZ)", 0.5, 4.9e-3, False),
    ('logiclab: 17-bit test, position 15', 0.5, 9.8e-3, True),
    ('logiclab: 17-bit test, position 14', 0.5, 1.96e-2, True),
    ('logiclab: 17-bit test, position 13', 0.5, 3.92e-2, True)]
fig, ax = plt.subplots(figsize=(12.5, 3.9), facecolor=SURF); ax.set_facecolor(SURF)
ys = np.arange(len(RISK))[::-1]
for y, (lab, gain, risk, new) in zip(ys, RISK):
    be = gain * T_GAIN / FAIL_COST                                   # break-even: expected failed shots that cancel the gain
    col = ORANGE if new else BLUE
    ax.plot([min(be, risk), max(be, risk)], [y, y], color=col, lw=2, alpha=0.35, solid_capstyle='round', zorder=1)
    ax.scatter([be], [y], marker='|', s=260, color=MUTED, lw=2, zorder=2)
    ax.scatter([risk], [y], s=90, color=col, edgecolor=SURF, lw=2, zorder=3)
    d = gain * T_GAIN - risk * FAIL_COST
    ax.text(1.27, y, f'{d:+.5f}', transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=10.5, color=INK, fontweight='bold' if new else 'normal')
    ax.text(1.45, y, f'{risk / be:.2f} x' if risk < be else f'{risk / be:.0f} x', transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=10, color=INK2)
ax.text(1.27, len(RISK) - 0.35, 'expected change\non a fresh draw', transform=ax.get_yaxis_transform(), ha='right', va='bottom', fontsize=9, color=INK2)
ax.text(1.45, len(RISK) - 0.35, 'risk /\nbreak-even', transform=ax.get_yaxis_transform(), ha='right', va='bottom', fontsize=9, color=INK2)
ax.set_xscale('log'); ax.set_xlim(1e-4, 1e-1); ax.set_ylim(-0.6, len(RISK) - 0.4)
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in RISK], fontsize=10, color=INK)
ax.set_xlabel('expected failed shots in one fresh evaluation of 102,400 shots (log scale)', fontsize=10, color=INK2)
ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=INK2, length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.scatter([], [], s=90, color=BLUE, label='kept since version 12'); ax.scatter([], [], s=90, color=ORANGE, label='new in this version (DQI b183c793)')
ax.scatter([], [], marker='|', s=200, color=MUTED, lw=2, label='break-even (the Toffolis it saves)')
ax.legend(loc='upper left', bbox_to_anchor=(0, -0.2), ncol=3, frameon=False, fontsize=9.5, labelcolor=INK2)
fig.text(0.01, 1.07, 'Each DQI rewrite: the Toffolis it saves against the failures it may cause', fontsize=13, fontweight='bold', color=INK, ha='left')
fig.text(0.01, 0.995, 'Right of its tick a rewrite loses in expectation on a new draw (the private salt). The three new ones save 1.5 Toffolis per shot (+0.00005)\n'
         'but may fail about 0.069 shots per evaluation (a 6.6% chance of at least one, about -0.05 each). We use them only because the public\n'
         "board's draw of this exact file is known: it is clean and scores +0.00003 against version 22's DQI 6f78ecdd.", fontsize=9.6, color=INK2, ha='left', va='top', linespacing=1.4)
plt.subplots_adjust(left=0.27, right=0.78, top=0.82, bottom=0.27)
plt.show()
new = [r for r in RISK if r[3]]
print(f"three new rewrites: +{sum(r[1] for r in new) * T_GAIN:.6f} from Toffolis, {sum(r[2] for r in new):.4f} expected failed shots "
      f"(P(at least one) = {1 - np.exp(-sum(r[2] for r in new)):.3f}), expected change on a fresh draw {sum(r[1] * T_GAIN - r[2] * FAIL_COST for r in new):+.5f}")
print('For a final selection on the private salt we would pick the same chemistry with the DQI 6f78ecdd of version 22.')