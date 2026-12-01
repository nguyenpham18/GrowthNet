#!/usr/bin/env python3
"""Sample clamped XOR dynamics and estimate temporal decision distributions."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import numpy as np
import networkx as nx
import yaml
from evaluate_solution import load_solution
from xor_corrected import grow, INPUTS, TARGETS

HERE = Path(__file__).resolve().parent


def distributions(outputs, bins=40, tie_tolerance=1e-12):
    difference = outputs[:, 1] - outputs[:, 0]
    labels = np.where(abs(difference) <= tie_tolerance, 2, (difference > 0).astype(int))
    decisions = np.bincount(labels, minlength=3) / len(labels)
    hist = np.array([np.histogram(outputs[:, j], bins=bins, range=(-1, 1))[0]
                     for j in range(2)], dtype=float) / len(outputs)
    return decisions, hist, labels


def window_stability(outputs, window, tolerance, count=6):
    """Compare separate recent windows, never only a diluting cumulative average."""
    if len(outputs) < window * count:
        return False, None
    blocks = [distributions(b)[:2] for b in np.split(outputs[-window * count:], count)]
    distances = []
    for i in range(count):
        for j in range(i):
            distances.append(float(np.abs(blocks[i][0] - blocks[j][0]).sum() / 2))
            distances.extend((np.abs(blocks[i][1] - blocks[j][1]).sum(axis=1) / 2).tolist())
    maximum = max(distances)
    return maximum <= tolerance, maximum


def classify_tail(states, tolerance=1e-8, max_period=64):
    """Finite-tail diagnostic of all node activations, not a chaos test."""
    tail = states[-2048:]
    if len(tail) < 4:
        return 'insufficient_samples', None
    if np.max(np.abs(tail[1:] - tail[:-1])) <= tolerance:
        return 'approximately_fixed', 1
    for period in range(2, min(max_period, len(tail) // 4) + 1):
        if np.max(np.abs(tail[period:] - tail[:-period])) <= tolerance:
            return 'approximately_periodic', period
    return 'varying_or_unresolved', None


def sample_case(graph, config, inputs, target, *, burn_in=1000, min_samples=10000,
                max_samples=50000, window=1000, tolerance=.02, patience=3):
    if burn_in < 0 or window < 1 or min_samples < 6 * window or max_samples < min_samples or patience < 1:
        raise ValueError('Require burn_in >= 0, window >= 1, min_samples >= 6*window, max_samples >= min_samples, patience >= 1')
    if not 0 <= tolerance < 1:
        raise ValueError('Histogram tolerance must be in [0, 1)')
    nodes = list(graph.nodes)
    indices = {node: i for i, node in enumerate(nodes)}
    ins = [indices[n] for n in config['input_nodes']]
    bias = indices[config['bias_node']]
    outs = [indices[n] for n in config['output_nodes']]
    weights = nx.to_numpy_array(graph, nodelist=nodes)
    state = np.zeros(len(nodes))
    state[ins], state[bias] = inputs, 1.
    states = np.empty((max_samples, len(nodes)))
    history, streak, stable = [], 0, False
    for step in range(burn_in + max_samples):
        state = np.tanh(weights.T @ state)
        state[ins], state[bias] = inputs, 1.
        if not np.isfinite(state).all():
            raise ValueError('Non-finite network state')
        if step < burn_in:
            continue
        n = step - burn_in + 1
        states[n - 1] = state
        if n % window == 0:
            outputs = states[:n, outs]
            ok, distance = window_stability(outputs, window, tolerance)
            streak = streak + 1 if ok and n >= min_samples else 0
            decisions, _, _ = distributions(outputs)
            history.append({'samples': n, 'decision_frequencies': decisions.tolist(),
                            'max_window_total_variation': distance, 'stable_checks': streak})
            if streak >= patience:
                stable = True
                break
    states = states[:n]
    outputs = states[:, outs]
    frequencies, histogram, labels = distributions(outputs)
    # Only choose a binary answer if it beats both the other answer and ties.
    best = int(np.argmax(frequencies))
    answer = best if best < 2 and frequencies[best] > np.max(np.delete(frequencies, best)) else None
    dynamics, period = classify_tail(states)
    margins = outputs[:, target] - outputs[:, 1 - target]
    result = {'input': list(inputs), 'target': int(target), 'burn_in': burn_in, 'samples': n,
              'total_updates': burn_in + n, 'distribution_stable': stable,
              'stop_reason': 'empirical_histograms_stable' if stable else 'sample_budget_exhausted',
              'decision_frequencies': {'no_0': float(frequencies[0]), 'yes_1': float(frequencies[1]),
                                       'tie': float(frequencies[2])},
              'empirical_p_correct': float(frequencies[target]), 'histogram_choice': answer,
              'choice_correct': answer == target, 'stable_correct_choice': stable and answer == target,
              'margin_pass_fraction': float(np.mean(margins >= config.get('xor_target_margin', .05))),
              'min_margin': float(margins.min()), 'mean_margin': float(margins.mean()),
              'tail_dynamics': dynamics, 'detected_period': period,
              'output_histograms': histogram.tolist(), 'histogram_bin_edges': np.linspace(-1, 1, 41).tolist(),
              'history': history}
    return result, outputs


def plot_cases(cases, traces, destination, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 4, figsize=(17, 13), layout='constrained')
    for column, (case, trace) in enumerate(zip(cases, traces)):
        freq = list(case['decision_frequencies'].values())
        ax = axes[0, column]
        bars = ax.bar(['No (0)', 'Yes (1)', 'Tie'], freq, color=['#2878b5', '#e1812c', '#888888'])
        ax.set_ylim(0, 1.15)
        for bar, value in zip(bars, freq):
            ax.text(bar.get_x() + bar.get_width()/2, value+.025, f'{value:.1%}', ha='center')
        answer = 'undecided' if case['histogram_choice'] is None else str(case['histogram_choice'])
        ax.set_title(f"Input {case['input']} | want {case['target']}\nChoice {answer} | " +
                     ('stable frequencies' if case['distribution_stable'] else 'NOT stabilized'), fontsize=11)
        ax.set_ylabel('Fraction of sampled updates')
        for output in (0, 1):
            axes[1, column].stairs(case['output_histograms'][output], case['histogram_bin_edges'],
                                  label=f'Output {4+output} (class {output})')
        axes[1, column].set(xlabel='Output activation', ylabel='Fraction in bin')
        axes[1, column].legend(fontsize=8)
        tail = trace[-300:]
        for output in (0, 1):
            axes[2, column].plot(np.arange(len(trace)-len(tail)+1, len(trace)+1), tail[:, output],
                                 label=f'Output {4+output}', linewidth=1)
        axes[2, column].set(xlabel='Sample after burn-in (last 300)', ylabel='Output activation', ylim=(-1.05, 1.05))
        axes[2, column].set_title(case['tail_dynamics'].replace('_', ' ') +
                                (f" (period {case['detected_period']})" if case['detected_period'] else ''), fontsize=10)
        h = case['history']
        for output in (0, 1, 2):
            axes[3, column].plot([x['samples'] for x in h], [x['decision_frequencies'][output] for x in h],
                                 label=['No', 'Yes', 'Tie'][output])
        axes[3, column].set(xlabel='Samples after burn-in', ylabel='Cumulative decision frequency', ylim=(-.03, 1.03))
        axes[3, column].legend(fontsize=8)
    fig.suptitle(title + '\nClamped inputs + bias = 1; empirical time frequencies, not softmax or proof of convergence', fontsize=15)
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, help='Comparison directory containing summary.json; default latest completed corrected run')
    parser.add_argument('--variants', nargs='+', choices=['inputs', 'latent'], default=['inputs'])
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--burn-in', type=int, default=1000)
    parser.add_argument('--min-samples', type=int, default=10000)
    parser.add_argument('--max-samples', type=int, default=50000)
    parser.add_argument('--window', type=int, default=1000)
    parser.add_argument('--tolerance', type=float, default=.02)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    from run_corrected import latest_completed, open_graph
    run = args.run_dir or latest_completed(HERE / 'runs/corrected')
    source = json.loads((run / 'summary.json').read_text())
    rows = [r for r in source['results'] if r['variant'] in args.variants and
            (args.seeds is None or r['seed'] in args.seeds)]
    if not rows:
        parser.error('No matching saved models')
    output = run / 'dynamics' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True)
    report = {'protocol': 'clamped_temporal_sampling', 'source_run': str(run.resolve()),
              'settings': {k: getattr(args, k) for k in ('burn_in','min_samples','max_samples','window','tolerance','patience')},
              'interpretation': 'One deterministic zero-initialized trajectory per input. Finite-window histogram stability is empirical; no chaos or global-convergence claim. Ties are separate.', 'results': []}
    images = []
    for row in rows:
        model_dir = Path(row['model_directory'])
        with (model_dir / 'config.yml').open() as f:
            config = yaml.load(f, Loader=yaml.Loader)
        if config.get('xor_protocol') != 'corrected':
            raise ValueError('Only corrected XOR checkpoints are supported')
        graph, _ = grow(load_solution(model_dir / 'solution_best.npy', config['optimizer']), config)
        cases, traces = [], []
        print(f"\n{row['variant']}, seed {row['seed']}", flush=True)
        for inputs, target in zip(INPUTS, TARGETS):
            case, trace = sample_case(graph, config, inputs, target, **report['settings'])
            cases.append(case); traces.append(trace)
            print(f"  {inputs}: want {target}, choice {case['histogram_choice']}, "
                  f"correct {case['empirical_p_correct']:.1%}, samples {case['samples']}, "
                  f"stable={case['distribution_stable']}, {case['tail_dynamics']}", flush=True)
        stem = f"{row['variant']}-seed-{row['seed']}"
        np.savez_compressed(output / f'{stem}-samples.npz', **{f'input_{i}': t for i,t in enumerate(traces)})
        picture = output / f'{stem}.png'
        plot_cases(cases, traces, picture, f"{row['variant']} seed {row['seed']}: long-run XOR dynamics")
        images.append(picture)
        report['results'].append({'variant': row['variant'], 'seed': row['seed'], 'model_directory': str(model_dir),
                                  'stable_correct_cases': sum(c['stable_correct_choice'] for c in cases), 'cases': cases})
        (output / 'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print('\nTEMPORAL SAMPLING RESULTS (separate from eight-step verification)')
    for row in report['results']:
        print(f"{row['variant']} seed {row['seed']}: {row['stable_correct_cases']}/4 stable, correct histogram choices")
    print(f'Results: {output}', flush=True)
    if not args.no_open:
        open_graph(images[0])


if __name__ == '__main__':
    main()
