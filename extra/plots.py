"""Generate vector figures visualizing CANNIER component trajectories (Figure 4)
and execution-context setup cost sensitivity (Figure 5) directly from frozen records.
Run from the artifact root: python -B extra/plots.py
"""
from pathlib import Path
import sys
for key in ('bottleneck', 'colorama', 'cffi'):
    try:
        if not getattr(__import__(key), '__file__', None):
            sys.modules[key] = None
    except ImportError:
        pass
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text

D = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(D / 'code'))
from common import rows, PROJECTS, SEEDS, RATIOS

O = D / 'generated'
O.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans'],
    'font.size': 8.5,
    'axes.labelsize': 8.2,
    'legend.fontsize': 6.6,
    'xtick.labelsize': 7.4,
    'ytick.labelsize': 7.4,
    'axes.linewidth': 0.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.size': 2.6,
    'ytick.major.size': 2.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 300,
    'text.color': '#142f40',
    'axes.labelcolor': '#142f40',
    'axes.edgecolor': '#567080',
})


def check_and_save(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [(t, t.get_window_extent(renderer)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    overlap = [(a.get_text(), b.get_text()) for i, (a, x) in enumerate(boxes)
               for b, y in boxes[i + 1:] if x.overlaps(y)]
    assert not overlap, f'Text overlap in {name}: {overlap}'
    for t, b in boxes:
        assert fig.bbox.contains(*b.p0) and fig.bbox.contains(*b.p1), f'Clipped in {name}: {t.get_text()}'
    fig.savefig(O / f'{name}.pdf', metadata={'Creator': 'Matplotlib', 'CreationDate': None, 'ModDate': None})
    fig.savefig(O / f'{name}.png', dpi=240)
    plt.close(fig)


# 1. Figure 4: CANNIER component & held-out five-of-five trajectories (from extra/component.csv & extra/panel.csv)
metrics = {}
for fname, field in [('component', 'tp'), ('panel', 'five')]:
    rr = rows(D / 'extra' / f'{fname}.csv')
    assert len(rr) == 14400
    idx = {(r['project'], int(r['seed']), float(r['budget']), r['method']): float(r[field]) for r in rr}
    for b in RATIOS:
        for m in ('direct95', 'defer95', 'progress', 'clean95', 'late', 'plan95', 'plan50'):
            metrics[field, b, m] = np.mean([np.mean([idx[p, sd, b, m] for sd in SEEDS]) for p in PROJECTS])

series = [
    ('plan95', 'Plan 0.95', '#126779', '-', 'o', 1.75, 4.0, 5),
    ('late', 'Delayed plan', '#133e57', '--', '^', 1.45, 3.8, 4),
    ('plan50', 'Plan 0.50', '#c58b1f', '-.', 'D', 1.35, 3.5, 4),
    ('progress', 'Progress', '#ac511b', ':', 's', 1.55, 3.6, 3),
    ('defer95', 'Defer 0.95', '#6e5c8f', (0, (3, 1.5, 1, 1.5)), 'v', 1.25, 3.5, 2),
    ('direct95', 'Direct 0.95', '#7f919b', ':', 'x', 1.25, 3.8, 2),
]

x = np.arange(len(RATIOS))
xlabels = ['0.5×', '1×', '2×', '4×']

for field, outname, ylabel, ymax, yticks in [
    ('tp', 'component-confirmed', 'Confirmed positives', 26.5, [0, 5, 10, 15, 20, 25]),
    ('five', 'component-heldout', 'On-time 5-of-5 checks', 22.0, [0, 5, 10, 15, 20]),
]:
    fig = plt.figure(figsize=(2.75, 1.98), dpi=200)
    ax = fig.add_axes([.20, .215, .775, .745])
    ax.grid(axis='y', color='#e3eaee', lw=0.6, zorder=0)
    for key, label, col, ls, mk, lw, ms, zo in series:
        y = [metrics[field, b, key] for b in RATIOS]
        ax.plot(x, y, color=col, ls=ls, marker=mk, lw=lw, ms=ms, label=label, zorder=zo)
    ax.set_xticks(x, xlabels)
    ax.set_yticks(yticks)
    ax.set_xlabel('Budget in modeled suite passes', fontsize=7.8, labelpad=3)
    ax.set_ylabel(ylabel, fontsize=7.6, labelpad=3)
    ax.set_xlim(-0.18, 3.18)
    ax.set_ylim(0, ymax)
    leg = ax.legend(loc='lower right', ncol=2, frameon=True, facecolor='white', framealpha=0.94,
                    edgecolor='#d0dce2', fontsize=6.4, borderpad=0.20, handlelength=0.95,
                    handletextpad=0.25, columnspacing=0.45, labelspacing=0.16)
    leg.get_frame().set_linewidth(0.5)
    check_and_save(fig, outname)


# 2. Figure 5: Execution context and fixed setup cost impact (from records/prices/parts/*.csv)
prices = pd.concat([pd.read_csv(f) for f in sorted((D / 'records/prices/parts').glob('*.csv'))], ignore_index=True)
configs = [
    ('shuffle', 0, 'Shuffled\n+0'),
    ('shuffle', 1, 'Shuffled\n+$\\bar{c}$'),
    ('shuffle', 9, 'Shuffled\n+$9\\bar{c}$'),
    ('ordinary', 0, 'Ordinary\n+0'),
]
vals = {m: [] for m in ('plan95', 'defer95', 'direct95')}
for env, alpha, _ in configs:
    sub = prices[(prices.environment == env) & (prices.alpha == alpha) & (prices.budget == 2)]
    means = sub.groupby(['project', 'method']).tp.mean().unstack()
    for m in vals:
        vals[m].append(means[m].mean())

fig = plt.figure(figsize=(4.85, 1.85), dpi=200)
ax = fig.add_axes([.125, .245, .855, .715])
ax.grid(axis='y', color='#e3eaee', lw=0.6, zorder=0)
gx = np.arange(len(configs))
w = 0.27
bars_spec = [
    ('plan95', 'Plan 0.95', '#126779', -w),
    ('defer95', 'Defer 0.95', '#ac511b', 0.0),
    ('direct95', 'Direct 0.95', '#8fa3ad', w),
]
for key, label, col, off in bars_spec:
    rects = ax.bar(gx + off, vals[key], width=w * 0.90, color=col, label=label, zorder=3)
    for rect, v in zip(rects, vals[key]):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.45, f'{v:.2f}',
                ha='center', va='bottom', fontsize=6.6, color='#142f40')

ax.set_xticks(gx, [c[2] for c in configs])
ax.set_yticks([0, 5, 10, 15, 20, 25])
ax.set_ylabel('Confirmed positives', fontsize=7.8, labelpad=4)
ax.set_ylim(0, 25.8)
ax.set_xlim(-0.55, 3.55)
leg = ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.93,
                edgecolor='#d0dce2', fontsize=7.0, borderpad=0.35, handlelength=1.3,
                handletextpad=0.5, labelspacing=0.25)
leg.get_frame().set_linewidth(0.5)
check_and_save(fig, 'context-cost')

print('Generated Figure 4 (component-confirmed, component-heldout) and Figure 5 (context-cost).')
