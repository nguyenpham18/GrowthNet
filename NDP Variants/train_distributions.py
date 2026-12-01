#!/usr/bin/env python3
"""Evolve NDP rules using empirical temporal decision probabilities, not softmax."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from evaluate_dynamics import sample_case, plot_cases
from xor_corrected import prepare, grow, INPUTS, TARGETS
from optimizers import NEAT
from utils import seed_python_numpy_torch_cuda

HERE = Path(__file__).resolve().parent


def probability_fitness(cases):
    """Equal weight for each input. A tied update earns no correct-decision credit."""
    return float(sum(c['empirical_p_correct'] for c in cases))


def evaluate_distribution(graph, config, settings):
    results = [sample_case(graph, config, x, y, **settings) for x,y in zip(INPUTS,TARGETS)]
    return [r[0] for r in results], [r[1] for r in results]


def distribution_fitness(config):
    settings = config['temporal_training_sampling']
    def fitness(individual):
        graph, _ = grow(individual, config)
        cases, _ = evaluate_distribution(graph, config, settings)
        return probability_fitness(cases)
    return fitness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=['inputs','latent'], default='inputs')
    parser.add_argument('--generations', type=int, default=50)
    parser.add_argument('--popsize', type=int, default=48)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--burn-in', type=int, default=512)
    parser.add_argument('--samples', type=int, default=4096)
    parser.add_argument('--window', type=int, default=512)
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    if args.generations < 1 or args.popsize < 2 or args.threads < 1 or args.burn_in < 0 or args.window < 1 or args.samples < 6*args.window:
        parser.error('Positive budgets required; samples must be at least six windows')
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    config = yaml.safe_load((HERE / f'xor_corrected_{args.variant}.yaml').read_text())
    # Separate objective tag prevents confusing this checkpoint with fixed-step fitness.
    config.update(xor_objective='temporal_probability', seed=args.seed, threads=args.threads,
                  neat_generations=args.generations, neat_popsize=args.popsize,
                  neat_stop_when_solved=False, print_every=1)
    config['temporal_training_sampling'] = dict(burn_in=args.burn_in, min_samples=args.samples,
        max_samples=args.samples, window=args.window, tolerance=.02, patience=1)
    prepare(config)
    output = HERE / 'runs/distributions' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True)
    (output/'config.yml').write_text(yaml.dump(config))
    seed_python_numpy_torch_cuda(args.seed)
    print(f'Results: {output}', flush=True)
    print(f'Training fitness = sum of empirical P(correct) over 4 inputs. '
          f'{args.samples} samples per input after {args.burn_in} burn-in updates.', flush=True)
    fitness = distribution_fitness(config)
    best, _, _, logger = NEAT(config, fitness)
    np.save(output/'solution_best.npy', best)
    logger.to_csv(output/'training.csv', index=False)
    from evaluate_solution import load_solution
    restored = load_solution(output/'solution_best.npy', 'NEAT')
    graph, _ = grow(restored, config)
    training_cases, _ = evaluate_distribution(graph, config, config['temporal_training_sampling'])
    verification_settings = dict(burn_in=1000, min_samples=10000, max_samples=50000,
                                 window=1000, tolerance=.02, patience=3)
    cases, traces = evaluate_distribution(graph, config, verification_settings)
    report = {'protocol':'temporal_probability', 'variant':args.variant, 'seed':args.seed,
        'fitness_definition':'sum of empirical correct-decision fractions; ties earn zero; range 0..4',
        'training_fitness':float(best.fitness), 'reloaded_training_fitness':probability_fitness(training_cases),
        'training_cases':training_cases, 'verification_settings':verification_settings,
        'long_run_fitness':probability_fitness(cases),
        'stable_correct_cases':sum(c['stable_correct_choice'] for c in cases),
        'cases':cases, 'nodes':len(graph), 'edges':graph.number_of_edges(),
        'limitations':'Finite samples of one deterministic zero-initialized trajectory per input. '
                       'Temporal frequencies are not softmax, independent trials, or proof of chaos/convergence.'}
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez_compressed(output/'samples.npz', **{f'input_{i}':t for i,t in enumerate(traces)})
    plot_cases(cases, traces, output/'distributions.png', f'Temporal-probability evolution: {args.variant}, seed {args.seed}')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8,4), layout='constrained')
    ax.plot(np.arange(1,len(logger)+1), -logger['pop_best_eval']/4, label='Best so far')
    ax.plot(np.arange(1,len(logger)+1), -logger['mean_eval']/4, label='Population mean')
    ax.set(xlabel='Generation', ylabel='Mean empirical P(correct)', ylim=(-.02,1.02),
           title='Evolution uses sampled decisions across time')
    ax.legend(); fig.savefig(output/'training.png', dpi=150); plt.close(fig)
    print('\nLONGER SAMPLING CHECK')
    for c in cases:
        print(f"Input {c['input']}: want {c['target']}, choice {c['histogram_choice']}, "
              f"P(correct)={c['empirical_p_correct']:.1%}, stable={c['distribution_stable']}, {c['tail_dynamics']}")
    print(f"Stable correct choices: {report['stable_correct_cases']}/4; training fitness {best.fitness:.4f}; "
          f"long-run fitness {report['long_run_fitness']:.4f}")
    print(output/'distributions.png', flush=True)
    if not args.no_open:
        from run_corrected import open_graph
        open_graph(output/'distributions.png')


if __name__ == '__main__':
    main()
