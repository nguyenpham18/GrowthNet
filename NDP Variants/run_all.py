#!/usr/bin/env python3
"""Run tests, three NDP experiments, checkpoint evaluation, and XOR diagnostics."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

HERE = Path(__file__).resolve().parent
EXPERIMENTS = ('xor_neat', 'xor_neat_latent', 'xor_neat_inputs')


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generations', type=positive_int, default=10)
    parser.add_argument('--popsize', type=positive_int, default=24)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--threads', type=positive_int, default=1)
    parser.add_argument('--skip-tests', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'runs')
    args = parser.parse_args()
    output = args.output_dir.resolve() / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(output / '.mpl-cache'),
               XDG_CACHE_HOME=str(output / '.cache'), PYTHONUNBUFFERED='1')
    report = {'status': 'running', 'python': sys.executable,
              'generations': args.generations, 'popsize': args.popsize,
              'seed': args.seed, 'threads': args.threads, 'steps': [], 'results': []}

    def save_report():
        (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')

    def run(label, command, cwd, log_path):
        print(f'\n=== {label} ===', flush=True)
        print(f'Log: {log_path}', flush=True)
        step = {'name': label, 'command': command, 'cwd': str(cwd), 'log': str(log_path)}
        report['steps'].append(step)
        save_report()
        with log_path.open('w') as log:
            with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as process:
                for line in process.stdout:
                    log.write(line)
                    print(line, end='', flush=True)
                step['exit_code'] = process.wait()
        save_report()
        if step['exit_code']:
            raise RuntimeError(f'{label} failed (exit {step["exit_code"]}); see {log_path}')
        return log_path.read_text()

    print(f'Results folder: {output}', flush=True)
    save_report()
    try:
        if not args.skip_tests:
            run('Tests', [sys.executable, '-m', 'pytest', '-q', 'tests_checks'],
                HERE, output / 'tests.log')
        for name in EXPERIMENTS:
            work = output / name
            work.mkdir()
            config = yaml.safe_load((HERE / f'{name}.yaml').read_text())
            config.update(neat_generations=args.generations, neat_popsize=args.popsize,
                          seed=args.seed, threads=args.threads, save_model=True,
                          render=False, visualise_network=False, early_stopping=False,
                          neat_stop_when_solved=False)
            conf = work / 'experiment.yaml'
            conf.write_text(yaml.safe_dump(config, sort_keys=False))
            run(f'{name}: train', [sys.executable, str(HERE / 'train.py'), '--conf', str(conf)],
                work, work / 'train.log')
            models = list((work / 'saved_models').iterdir())
            if len(models) != 1 or not (models[0] / 'solution_best.npy').is_file():
                raise RuntimeError(f'Expected one saved model under {work / "saved_models"}')
            model = models[0]
            evaluation = run(f'{name}: evaluate',
                             [sys.executable, str(HERE / 'evaluate_solution.py'), '--id', model.name,
                              '--generate_animations', 'false'], work, work / 'evaluate.log')
            diagnostic = run(f'{name}: XOR tie check',
                             [sys.executable, str(HERE / 'check_ties.py'), str(model)],
                             work, work / 'ties.log')
            score = re.search(r'Evaluation fitness:\s*([-+\d.eE]+)', evaluation)
            margin_score = re.search(r'honest score \(ties count as wrong\) = (\d+)/4', diagnostic)
            report['results'].append({'experiment': name,
                                      'fitness': float(score[1]) if score else None,
                                      'xor_margin_score': int(margin_score[1]) if margin_score else None,
                                      'model_directory': str(model)})
            save_report()
        with (output / 'summary.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report['results'][0]))
            writer.writeheader()
            writer.writerows(report['results'])
        run('Visual report', [sys.executable, str(HERE / 'visualize_results.py'), str(output)],
            HERE, output / 'visuals.log')
        report['status'] = 'completed'
        save_report()
        print('\nAll runs completed. Short runs do not establish convergence.')
        for result in report['results']:
            print(f"{result['experiment']}: fitness={result['fitness']}, "
                  f"XOR margin score={result['xor_margin_score']}/4")
        print(f'Summary: {output / "summary.csv"}')
        print(f'Visual explanation: {output / "results.png"}')
        print(f'Training replay: {output / "training.gif"}')
        return 0
    except (OSError, RuntimeError, KeyboardInterrupt) as error:
        report['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        report['error'] = str(error)
        save_report()
        print(f'\nRun {report["status"]}: {error}\nDetails: {output / "summary.json"}', file=sys.stderr)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
