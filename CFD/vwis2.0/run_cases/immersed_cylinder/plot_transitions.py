"""Show initialization and the sixth cycle of the 256-step IBM trajectory."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def read(path):
    with path.open(newline='', encoding='ascii') as source:
        rows = list(csv.DictReader(source))
    keys = ('step', 'time', 'newly_covered', 'newly_revealed', 'pressure_force_y', 'initial_divergence')
    data = np.array([[float(row[key]) for row in rows] for key in keys])
    if data.shape != (len(keys), 1537) or not np.isfinite(data).all():
        raise ValueError('Expected initialization and six complete 256-step cycles')
    step, time, covered, revealed, pressure, divergence = data
    if not np.array_equal(step, np.arange(1537)) or np.max(abs(time-step*0.00125)) > 1e-12:
        raise ValueError('Noncontiguous steps or wrong sampling time')
    if np.any(covered < 0) or np.any(revealed < 0):
        raise ValueError('Invalid transition count')
    change = covered+revealed > 0
    return step[1:], change[1:] | change[:-1], abs(np.diff(pressure)), abs(np.diff(divergence))


def draw(path, out):
    step, near, pressure, divergence = read(path)
    blue, rust, ink = '#155a78', '#b6480b', '#1d2937'
    style = {'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10,
             'axes.edgecolor': '#85939f', 'text.color': ink, 'axes.labelcolor': ink,
             'xtick.color': ink, 'ytick.color': ink, 'axes.titleweight': 'bold'}
    with mpl.rc_context(style):
        fig, axes = plt.subplots(2, 2, sharex='col', sharey='row', figsize=(10.8, 5.4),
                                 width_ratios=(1, 2.9), layout='constrained')
        for col, (begin, end, stride, title) in enumerate([
                (1, 24, 6, 'A   Startup'), (1281, 1536, 32, 'B   Sixth cycle')]):
            axes[0, col].set_title(title, loc='left', pad=10)
            use = (step >= begin) & (step <= end)
            for row, values in enumerate((pressure, divergence)):
                ax = axes[row, col]
                if np.any(values[use] <= 0):
                    raise ValueError('Logarithmic plot requires positive absolute increments')
                ax.set_yscale('log', base=10)
                ax.grid(axis='y', color='#dbe2e7', linewidth=.65)
                ax.set_axisbelow(True)
                ax.plot(step[use], values[use], color='#95a6ae', linewidth=.65, zorder=1)
                for subset, color, marker, size in [(~near, blue, 'o', 11), (near, rust, '^', 20)]:
                    mask = use & subset
                    ax.scatter(step[mask], values[mask], color=color, marker=marker, s=size, linewidths=0)
                ax.set_xticks([begin, *range(begin-1+stride, end+1, stride)])
                ax.set_xlim(begin-0.025*(end-begin), end+0.025*(end-begin))
                ax.tick_params(which='minor', length=0)
        axes[0, 0].set_ylabel(r'$|\Delta F_{p,y}|$')
        axes[1, 0].set_ylabel(r'$|\Delta\,\Vert\nabla\!\cdot u^*\Vert_\infty|$')
        fig.supxlabel('Step at the end of each interval', fontsize=11)
        fig.legend(handles=[
            Line2D([], [], marker='^', color=rust, ls='none', label='Mask changed at either endpoint'),
            Line2D([], [], marker='o', color=blue, ls='none', label='No change at either endpoint')],
            loc='outside upper center', ncol=2, frameon=False)
        with out.open('xb') as stream:
            fig.savefig(stream, format='png', dpi=180, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    draw(args.csv, args.out)
