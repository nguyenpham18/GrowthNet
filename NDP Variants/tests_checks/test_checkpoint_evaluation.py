"""Exercise training, serialization and evaluation through the public CLIs."""
import os
import re
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

NDP_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('name,optimizer,embryo', [
    ('xor_cmaes', 'CMAES', False),
    ('xor_neat', 'NEAT', False),
    ('xor_embryo_cmaes', 'CMAES', True),
    ('xor_embryo_neat', 'NEAT', True),
    ('xor_neat_latent', 'NEAT', True),
    ('xor_neat_inputs', 'NEAT', True),
])
def test_train_and_evaluate_checkpoint(tmp_path, name, optimizer, embryo):
    config = yaml.safe_load((NDP_DIR / f'{name}.yaml').read_text())
    assert config['optimizer'] == optimizer
    assert (config.get('initial_graph') == 'embryo') == embryo
    config.update(generations=1, popsize=8, neat_generations=3, neat_popsize=8,
                  threads=1, seed=1, render=False, visualise_network=False,
                  save_model=True, early_stopping=False, print_every=1)
    if name == 'xor_neat_inputs':
        config['threads'] = 2
    conf = tmp_path / 'experiment.yaml'
    conf.write_text(yaml.safe_dump(config))
    env = dict(os.environ, MPLBACKEND='Agg')

    def run(script, *args):
        result = subprocess.run([sys.executable, str(NDP_DIR / script), *args],
                                cwd=tmp_path, env=env, capture_output=True,
                                text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    training_output = run('train.py', '--conf', str(conf), '--generations', '3', '--popsize', '8', '--seed', '1')
    model = next((tmp_path / 'saved_models').iterdir())
    assert (model / 'solution_best.npy').exists()
    output = run('evaluate_solution.py', '--id', model.name,
                 '--generate_animations', 'false', '--random_seed', '0')
    trained_fitness = -float(re.search(r'Best single loss found was ([^\s]+)', training_output)[1])
    evaluated_fitness = float(re.search(r'Evaluation fitness: ([^\s]+)', output)[1])
    assert evaluated_fitness == pytest.approx(trained_fitness)
    assert 'Generating growth visualisations' not in output
    assert 'Using random seed' not in output
    if optimizer == 'NEAT':
        assert 'Saved NEAT fitness:' in output
    else:
        assert 'Sumcheck best:' in output

    if name in ('xor_neat_latent', 'xor_neat_inputs'):
        diagnostic = run('check_ties.py', str(model))
        assert 'honest score (ties count as wrong)' in diagnostic
        assert ('state: input_reachability' if name.endswith('inputs') else 'state: latent') in diagnostic
