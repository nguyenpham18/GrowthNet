#!/usr/bin/env python3
"""Turn a completed run_all output directory into a PNG report and animated GIF."""
import argparse
import csv
import json
import os
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
NAMES = {'xor_neat': 'Vanilla NDP + NEAT', 'xor_neat_latent': 'Latent state',
         'xor_neat_inputs': 'Discrete input state'}
COLORS = ['#516677', '#296cc4', '#b25719']


def read_run(directory):
    summary = json.loads((directory / 'summary.json').read_text())
    experiments = []
    for result in summary['results']:
        name = result['experiment']
        work = directory / name
        models = list((work / 'saved_models').glob('*/logger.csv'))
        if len(models) != 1:
            raise ValueError(f'Expected one training log for {name}')
        with models[0].open() as handle:
            rows = list(csv.DictReader(handle))
        best = [-float(row['pop_best_eval']) for row in rows]
        means = [-float(row['mean_eval']) for row in rows]
        if not best:
            raise ValueError(f'Empty training log for {name}')
        running = []
        for value in best:
            running.append(max(value, running[-1]) if running else value)
        text = (work / 'ties.log').read_text()
        cases = []
        pattern = r'x=\((\d), (\d)\) want (\d).*?out0=([+\-\d.eE]+) out1=([+\-\d.eE]+).*?argmax=(\d+)'
        for match in re.finditer(pattern, text):
            a, b, expected, out0, out1, prediction = match.groups()
            margin = float(out1) - float(out0)
            correct_margin = margin if expected == '1' else -margin
            status = 'Clear correct' if correct_margin > 1e-6 else 'Tie / too close' if abs(margin) <= 1e-6 else 'Wrong'
            cases.append({'input': f'{a}, {b}', 'expected': int(expected), 'status': status})
        experiments.append(dict(result, label=NAMES.get(name, name), best=running,
                                mean=means, cases=cases))
    if not experiments:
        raise ValueError('No completed experiments to visualize')
    return summary, experiments


def generate_report(directory):
    directory = Path(directory).resolve()
    summary, experiments = read_run(directory)
    os.environ.setdefault('MPLCONFIGDIR', str(directory / '.mpl-cache'))
    os.environ.setdefault('XDG_CACHE_HOME', str(directory / '.cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    import numpy as np

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'axes.labelcolor': '#334155',
                         'text.color': '#172b3a', 'axes.edgecolor': '#cbd5e1',
                         'figure.facecolor': '#f8fafc', 'axes.facecolor': '#f8fafc'})
    fig = plt.figure(figsize=(14, 10), layout='constrained')
    grid = fig.add_gridspec(3, len(experiments), height_ratios=[1.3, 1, .9])
    fig.suptitle(f'NDP results, explained\n{summary.get("generations", "?")} generations · '
                 f'{summary.get("popsize", "?")} candidates per generation · seed {summary.get("seed", "?")}', fontsize=21)
    ax = fig.add_subplot(grid[0, :])
    x = np.arange(len(experiments))
    values = [e['fitness'] if e['fitness'] is not None else np.nan for e in experiments]
    margins = [e['xor_margin_score'] if e['xor_margin_score'] is not None else np.nan for e in experiments]
    bars1 = ax.bar(x - .18, values, .34, color='#9aabb8', label='Reported score')
    bars2 = ax.bar(x + .18, margins, .34, color='#296cc4', label='Clear correct answers (margin > 0.000001)')
    ax.bar_label(bars1, fmt='%.0f / 4', padding=5)
    ax.bar_label(bars2, fmt='%.0f / 4', padding=5)
    ax.set_xticks(x, [e['label'] for e in experiments])
    ax.set_ylim(0, 5.3)
    ax.set_yticks(range(5))
    ax.set_ylabel('XOR answers correct')
    ax.set_title('Does the saved model actually distinguish the answers?', loc='left', pad=14)
    ax.legend(loc='upper center', ncol=2, frameon=False)
    ax.text(.01, .97, 'Higher is better', transform=ax.transAxes, va='top', color='#526475')
    low = min(0, min(min(e['mean']) for e in experiments)) - .15
    high = max(4, max(max(e['best']) for e in experiments)) + .3
    for index, exp in enumerate(experiments):
        ax = fig.add_subplot(grid[1, index])
        generations = range(1, len(exp['best']) + 1)
        ax.plot(generations, exp['best'], color=COLORS[index % 3], marker='o', markersize=4, label='Best found so far')
        ax.plot(generations, exp['mean'], color='#7c8995', linestyle='--', label='Population average')
        ax.set_title(exp['label'], fontsize=12, loc='left')
        ax.set_ylim(low, high)
        ax.set_xlabel('Generation (1 = first population)')
        ax.set_ylabel('Fitness')
        ax.grid(axis='y', alpha=.18)
        ax.legend(loc='lower right', fontsize=9, frameon=False)
    ax = fig.add_subplot(grid[2, :])
    ax.axis('off')
    ax.set_title('Each XOR input: the two inputs differ → answer 1; otherwise → answer 0', loc='left', pad=12)
    inputs = [('0, 0', 0), ('0, 1', 1), ('1, 0', 1), ('1, 1', 0)]
    contents = []
    fills = []
    status_colors = {'Clear correct': '#d5eade', 'Tie / too close': '#fff0d0', 'Wrong': '#f6dada', 'Unavailable': '#e4e8ec'}
    for exp in experiments:
        lookup = {case['input']: case['status'] for case in exp['cases']}
        row = [lookup.get(inp, 'Unavailable') for inp, _ in inputs]
        contents.append([exp['label'], *row])
        fills.append(['#edf2f7', *[status_colors[s] for s in row]])
    table = ax.table(cellText=contents, cellColours=fills,
                     colLabels=['Saved model', *[f'{inp} → {expected}' for inp, expected in inputs]],
                     cellLoc='center', loc='center', bbox=[0, .2, 1, .66])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for cell in table.get_celld().values():
        cell.set_edgecolor('#f8fafc')
    ax.text(0, .03, 'A tie can receive a point because argmax picks the first output. It does not show a clear decision.\n'
            'These are short, single-seed runs. Compare the two state variants directly; the vanilla baseline also uses a different starting graph.',
            transform=ax.transAxes, fontsize=10)
    png = directory / 'results.png'
    fig.savefig(png, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(experiments), figsize=(14, 4.6), squeeze=False, layout='constrained')
    artists = []
    length = max(len(e['best']) for e in experiments)
    # Limit long experiments to 100 replay frames; curves still contain every recorded generation.
    frames = sorted(set(np.linspace(1, length, min(100, length), dtype=int)))
    for index, (ax, exp) in enumerate(zip(axes[0], experiments)):
        ax.set(xlim=(1, max(2, length)), ylim=(low, high), xlabel='Generation', ylabel='Fitness')
        ax.set_title(exp['label'])
        ax.grid(axis='y', alpha=.18)
        best, = ax.plot([], [], color=COLORS[index % 3], linewidth=2.5, label='Best so far')
        mean, = ax.plot([], [], color='#7c8995', linestyle='--', label='Population average')
        marker, = ax.plot([], [], 'o', color=COLORS[index % 3])
        ax.legend(loc='lower right', frameon=False, fontsize=10)
        artists.append((best, mean, marker))
    title = fig.suptitle('Training replay: recorded fitness over generations', fontsize=17)
    def update(frame):
        title.set_text(f'Training replay · generation {frame} of {length} (not network growth)')
        for exp, (best, mean, marker) in zip(experiments, artists):
            count = min(frame, len(exp['best']))
            xs = list(range(1, count + 1))
            best.set_data(xs, exp['best'][:count])
            mean.set_data(xs, exp['mean'][:count])
            marker.set_data([count], [exp['best'][count - 1]])
    animation = FuncAnimation(fig, update, frames=frames, interval=650, repeat=False)
    gif = directory / 'training.gif'
    animation.save(gif, writer=PillowWriter(fps=2), dpi=100)
    plt.close(fig)
    (directory / 'VISUALS.md').write_text(
        '# Understanding the results\n\n![Results](results.png)\n\n![Training replay](training.gif)\n\n'
        'The replay uses recorded training statistics, not invented intermediate measurements or network-growth frames. '
        'CSV objectives are negated to display fitness; the best-so-far curve is the cumulative maximum. '
        'A negative population average means some candidate networks were too small and received a penalty.\n\n'
        'Reported score uses argmax; clear-correct score requires the correct output to exceed the other by more than 1e-6. '
        'Unknown diagnostics are shown as unavailable, never as a zero score.\n')
    return png, gif


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', nargs='?', type=Path, help='Defaults to the latest completed run')
    args = parser.parse_args()
    directory = args.run_directory
    if directory is None:
        runs = sorted(p.parent for p in (HERE / 'runs').glob('*/summary.json')
                      if json.loads(p.read_text()).get('status') == 'completed')
        if not runs:
            parser.error('No completed runs found; run run_all.py first')
        directory = runs[-1]
    for path in generate_report(directory):
        print(path)
