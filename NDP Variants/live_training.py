#!/usr/bin/env python3
"""Live local Matplotlib window; reads atomic progress snapshots from training."""
import argparse
import json
from pathlib import Path


def read_snapshot(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def draw_progress(fig, axes, root):
    summary = read_snapshot(root / 'summary.json') or {}
    for ax in axes.flat:
        ax.clear()
    modes = [('latent', 'Latent state'), ('inputs', 'Discrete inputs')]
    latest = None
    for column, (mode, label) in enumerate(modes):
        top, bottom = axes[:, column]
        top.set_title(label, fontsize=15)
        top.set(xlabel='Generation', ylabel='XOR cases passing the margin check', ylim=(-.15, 4.4))
        top.set_yticks(range(5))
        top.axhline(4, color='#23915b', linestyle='--', alpha=.6)
        bottom.set(xlabel='Generation', ylabel='Margin fitness (not accuracy)', ylim=(-4.3, 4.3))
        for entry in summary.get('progress_files', []):
            if entry['variant'] != mode:
                continue
            data = read_snapshot(entry['path'])
            if not data or not data.get('history'):
                continue
            history = data['history']
            xs = [row['generation'] for row in history]
            top.plot(xs, [row['cases_passed'] for row in history], marker='.', label=f"Run {entry['seed']}")
            bottom.plot(xs, [row['best_fitness'] for row in history], label=f"Run {entry['seed']}")
            if latest is None or data['updated_at'] > latest['updated_at']:
                latest = dict(data, variant=label, seed=entry['seed'])
        for ax in (top, bottom):
            ax.set_xlim(1, max(2, summary.get('generations', 2)))
            ax.grid(axis='y', alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
            if ax.lines and ax.get_legend_handles_labels()[0]:
                ax.legend(loc='lower right', fontsize=9)
    status = summary.get('status', 'starting')
    if status == 'completed':
        counts = []
        for mode, label in modes:
            rows = [row for row in summary.get('results', []) if row['variant'] == mode]
            counts.append(f"{label}: {sum(row['solved'] for row in rows)}/{len(rows)} runs verified solved")
        title = 'Training finished — ' + ' | '.join(counts)
    elif status in ('failed', 'interrupted'):
        title = f"Training {status} — see the terminal for details"
    elif latest:
        title = f"LIVE — {latest['variant']}, run {latest['seed']}, generation {latest['history'][-1]['generation']}/{summary['generations']}"
    else:
        title = 'LIVE — preparing training (tests may be running)'
    fig.suptitle(title, fontsize=13)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('--snapshot', type=Path, help='Render one frame without opening a window')
    args = parser.parse_args()
    import matplotlib
    if args.snapshot:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    fig.canvas.manager.set_window_title('XOR — Live training')
    draw_progress(fig, axes, args.run_directory)
    if args.snapshot:
        fig.savefig(args.snapshot, dpi=120)
        plt.close(fig)
        return
    # Keep the window open after training; closing it does not stop training.
    def update(_):
        status = draw_progress(fig, axes, args.run_directory)
        if status in ('completed', 'failed', 'interrupted'):
            animation.event_source.stop()
    animation = FuncAnimation(fig, update, interval=1000, cache_frame_data=False)
    plt.show()


if __name__ == '__main__':
    main()
