#!/usr/bin/env python3
"""Compare corrected latent and discrete NDP across matched random seeds."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml
from run_all import positive_int

HERE = Path(__file__).resolve().parent


def plot_results(results, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    modes = ['latent', 'inputs']
    labels = ['Latent state', 'Discrete input state']
    colors = ['#296cc4', '#b25719']
    for index, mode in enumerate(modes):
        rows = [row for row in results if row['variant'] == mode]
        solved = sum(row['solved'] for row in rows)
        axes[0].bar(index, solved, color=colors[index], width=.5)
        axes[0].text(index, solved + .06, f'{solved}/{len(rows)} seeds', ha='center')
        for offset, row in enumerate(rows):
            x = index + (offset - (len(rows) - 1) / 2) * min(.12, .65 / len(rows))
            axes[1].scatter(x, row['min_margin'], color=colors[index], s=45)
            axes[1].annotate(f"seed {row['seed']}", (x, row['min_margin']), xytext=(4, 5),
                             textcoords='offset points', fontsize=9)
    axes[0].set_title('Verified XOR solutions')
    axes[0].set_ylabel('Seeds passing all 4 cases in all 24 orders')
    maximum_seeds = max(sum(r['variant'] == mode for r in results) for mode in modes)
    axes[0].set_ylim(0, maximum_seeds + .6)
    axes[0].set_yticks(range(maximum_seeds + 1))
    target = results[0]['target_margin']
    axes[1].axhline(target, color='#657482', linestyle='--', label=f'Required margin: {target}')
    axes[1].set_title('Weakest XOR answer in each run')
    axes[1].set_ylabel('Minimum correct-output margin; higher is better')
    axes[1].legend(loc='upper right', fontsize=9)
    axes[1].margins(x=.18, y=.15)
    for ax in axes:
        ax.set_xticks([0, 1], labels)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
    fig.suptitle('Corrected XOR: bias + output roles + independent inputs', fontsize=15)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def latest_completed(root):
    candidates = []
    for path in Path(root).glob('*/summary.json'):
        try:
            report = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if report.get('status') == 'completed' and report.get('results'):
            candidates.append(path.parent)
    if not candidates:
        raise ValueError('No completed comparison found. Run training first.')
    return sorted(candidates)[-1]


def open_graph(path):
    command = (['open', str(path)] if sys.platform == 'darwin' else
               ['cmd', '/c', 'start', '', str(path)] if sys.platform == 'win32' else
               ['xdg-open', str(path)])
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        if result.returncode == 0:
            print('Opening the graph in your image viewer...')
            return True
    except (OSError, subprocess.TimeoutExpired):
        pass
    print(f'Could not open the image viewer. Open this file: {path}')
    return False


def present_results(report, output, open_image=True):
    rows = report['results']
    labels = {'latent': 'Latent state', 'inputs': 'Discrete inputs'}
    print('\nXOR RESULTS')
    print('Each # counts one passing case; four # symbols means 4/4 passed.')
    print('A training run solves XOR only when all 4 cases pass in every input order.\n')
    print(f"{'Model':<18} {'Run':<7} {'Cases passed':<15} Result")
    print('-' * 58)
    for row in rows:
        count = row['clear_correct']
        bar = '#' * count + '.' * (4 - count)
        status = 'SOLVED' if row['solved'] else 'Not solved yet'
        print(f"{labels.get(row['variant'], row['variant']):<18} {row['seed']:<7} [{bar}] {count}/4     {status}")
    print('\nSuccessful training runs')
    for mode, label in labels.items():
        group = [row for row in rows if row['variant'] == mode]
        solved = sum(row['solved'] for row in group)
        print(f"  {label:<18} {solved} of {len(group)} solved XOR")
    print('\nEach run uses a different random seed. More runs help measure reliability.')
    graph = Path(output) / 'corrected_results.png'
    if not graph.exists():
        plot_results(rows, graph)
    if open_image:
        open_graph(graph)
    else:
        print(f'Graph: {graph}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--generations', type=positive_int, default=150)
    parser.add_argument('--popsize', type=positive_int, default=64)
    parser.add_argument('--threads', type=positive_int, default=1)
    parser.add_argument('--skip-tests', action='store_true')
    parser.add_argument('--no-live', action='store_true', help='Disable the live graph window')
    parser.add_argument('--show-latest', action='store_true', help='Display the latest completed results without retraining')
    parser.add_argument('--no-open', action='store_true', help='Disable live and final graph windows')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'runs' / 'corrected')
    args = parser.parse_args()
    if args.show_latest:
        try:
            output = latest_completed(args.output_dir)
        except ValueError as error:
            parser.error(str(error))
        present_results(json.loads((output / 'summary.json').read_text()), output, not args.no_open)
        return 0
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Provide distinct seeds')
    output = args.output_dir.resolve() / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True)
    env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(output / '.mpl-cache'),
               XDG_CACHE_HOME=str(output / '.cache'), PYTHONUNBUFFERED='1')
    report = {'status': 'running', 'protocol': 'corrected', 'seeds': args.seeds,
              'generations': args.generations, 'popsize': args.popsize,
              'training_evaluations_per_run': args.generations * args.popsize,
              'results': [], 'steps': [], 'progress_files': []}
    def save():
        temporary = output / 'summary.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(output / 'summary.json')
    def run(label, command, cwd, log_path):
        print(f'{label}...', flush=True)
        step = {'label': label, 'command': command, 'log': str(log_path)}
        report['steps'].append(step)
        save()
        with log_path.open('w') as log:
            result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        step['exit_code'] = result.returncode
        save()
        if result.returncode:
            raise RuntimeError(f'{label} failed; see {log_path}')
    save()
    viewer = None
    if not args.no_live and not args.no_open:
        viewer_env = dict(env)
        viewer_env.pop('MPLBACKEND', None)
        if sys.platform == 'darwin':
            viewer_env['MPLBACKEND'] = 'MacOSX'
        with (output / 'live-viewer.log').open('w') as log:
            viewer = subprocess.Popen([sys.executable, str(HERE / 'live_training.py'), str(output)],
                                      env=viewer_env, stdout=log, stderr=subprocess.STDOUT)
        print('Opening a live training graph. It updates after each generation.', flush=True)
    print(f'XOR comparison: {len(args.seeds)} random seeds, {args.generations} generations, {args.popsize} candidates per generation.\n', flush=True)
    try:
        if not args.skip_tests:
            run('Tests', [sys.executable, '-m', 'pytest', '-q', 'tests_checks'], HERE, output / 'tests.log')
            print('Tests passed.\n', flush=True)
        for seed in args.seeds:
            for mode in ('latent', 'inputs'):
                work = output / f'seed-{seed}' / mode
                work.mkdir(parents=True)
                config = yaml.safe_load((HERE / f'xor_corrected_{mode}.yaml').read_text())
                config.update(seed=seed, threads=args.threads, neat_generations=args.generations,
                              neat_popsize=args.popsize, neat_stop_when_solved=False,
                              early_stopping=False, render=False, visualise_network=False)
                config['progress_path'] = str(work / 'progress.json')
                report['progress_files'].append({'seed': seed, 'variant': mode, 'path': config['progress_path']})
                save()
                conf = work / 'experiment.yaml'
                conf.write_text(yaml.safe_dump(config, sort_keys=False))
                run(f'{"Latent state" if mode == "latent" else "Discrete inputs"}, run {seed}: training', [sys.executable, str(HERE / 'train.py'), '--conf', str(conf)], work, work / 'train.log')
                models = list((work / 'saved_models').iterdir())
                if len(models) != 1:
                    raise RuntimeError(f'Expected exactly one checkpoint in {work}')
                verification_path = work / 'verification.json'
                run(f'Run {seed}: checking all four XOR inputs', [sys.executable, str(HERE / 'verify_xor.py'), str(models[0]),
                                                    '--output', str(verification_path)], work, work / 'verify.log')
                verified = json.loads(verification_path.read_text())
                row = {key: verified[key] for key in ('seed', 'fitness', 'clear_correct', 'min_margin',
                                                       'target_margin', 'order_independent', 'solved')}
                row.update(variant=mode, model_directory=str(models[0]))
                report['results'].append(row)
                save()
                status = 'SOLVED' if verified['solved'] else 'not solved yet'
                print(f"  {verified['clear_correct']}/4 cases passed — {status}.\n", flush=True)
        with (output / 'summary.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report['results'][0]))
            writer.writeheader()
            writer.writerows(report['results'])
        os.environ.setdefault('MPLCONFIGDIR', str(output / '.mpl-cache'))
        os.environ.setdefault('XDG_CACHE_HOME', str(output / '.cache'))
        plot_results(report['results'], output / 'corrected_results.png')
        report['status'] = 'completed'
        save()
        live_open = viewer is not None and viewer.poll() is None
        present_results(report, output, not args.no_open and not live_open)
        return 0
    except (OSError, RuntimeError, KeyboardInterrupt) as error:
        report.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        save()
        print(f'{report["status"]}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
