from pathlib import Path
import copy
import json
import os
import subprocess
import sys

import networkx as nx
import numpy as np
import pytest
import yaml

from neat_core import RULES, InnovationTracker, new_individual
from xor_corrected import (prepare, grow, role_features, evaluate_graph,
                           verify_graph, margin_fitness, validate)

HERE = Path(__file__).resolve().parents[1]


def configuration(mode='inputs'):
    config = yaml.safe_load((HERE / f'xor_corrected_{mode}.yaml').read_text())
    prepare(config)
    return config


def known_solution():
    """Test-only feedforward XOR witness. Never inserted into evolution."""
    graph = nx.DiGraph()
    graph.add_nodes_from(range(7))
    for node in (3, 6):
        graph.add_edge(0, node, weight=.5)
        graph.add_edge(1, node, weight=.5)
    graph.add_edge(2, 3, weight=-.25)
    graph.add_edge(2, 6, weight=-.75)
    for source, w0, w1 in [(3, -1, 1), (6, 1, -1), (2, .44, -.44)]:
        graph.add_edge(source, 4, weight=w0)
        graph.add_edge(source, 5, weight=w1)
    return graph


def test_evaluator_accepts_real_xor_in_all_orders_and_rejects_zero_ties():
    config = configuration()
    result = verify_graph(known_solution(), config)
    assert result['solved'] and result['orders_checked'] == 24
    assert result['fitness'] == 4 and result['min_margin'] >= .05
    graph = nx.DiGraph()
    graph.add_nodes_from(range(6))
    result = verify_graph(graph, config)
    assert result['clear_correct'] == 0 and result['fitness'] == 0
    assert not result['solved']


def test_constant_bias_makes_zero_input_distinguishable():
    config = configuration()
    graph = known_solution()
    assert evaluate_graph(graph, config)[0]['passes']
    graph.remove_edges_from(list(graph.out_edges(config['bias_node'])))
    assert evaluate_graph(graph, config)[0]['outputs'] == [0., 0.]


def test_independent_cases_do_not_depend_on_previous_input():
    config = configuration()
    graph = known_solution()
    baseline = {tuple(c['input']): c['outputs'] for c in evaluate_graph(graph, config)}
    for order in [(3, 2, 1, 0), (2, 0, 3, 1), (3, 3, 0, 0)]:
        for case in evaluate_graph(graph, config, order):
            np.testing.assert_array_equal(case['outputs'], baseline[tuple(case['input'])])


def test_margin_objective_rewards_separation_and_has_no_tie_credit():
    def score(m):
        return margin_fitness([{'margin': m}] * 4, .05)
    assert score(-.05) < score(0) < score(.01) < score(.05)
    assert score(0) == 0 and score(.05) == 4


@pytest.mark.parametrize('mode', ['latent', 'inputs'])
def test_roles_break_output_symmetry_without_changing_state_representation(mode):
    config = configuration(mode)
    individual = new_individual({k: InnovationTracker() for k in RULES},
                                config['node_embedding_size'], config['nb_params_coevolve_initial_embeddings'],
                                evolve_transform=config['NN_transform_node_embedding_during_growth'],
                                rule_input_width=config['rule_input_width'])
    # Force hidden-node division to test role assignment after growth.
    for conn in individual.growth.connections.values():
        conn.weight = float(conn.in_node == config['rule_input_width'])
    original_graph = copy.deepcopy(config['shared_intial_graph'])
    graph, state = grow(individual, config)
    assert len(graph) == 21  # 5 protected nodes + 16 hidden descendants.
    assert nx.utils.graphs_equal(original_graph, config['shared_intial_graph'])
    features = role_features(graph, state, config)
    assert not np.array_equal(features[4], features[5])
    np.testing.assert_array_equal(features[2, -6:], [0, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(features[20, -6:], [0, 0, 0, 1, 0, 0])
    assert state.shape == (21, 2)
    if mode == 'inputs':
        assert individual.init_emb == [] and individual.transform is None
        assert set(np.unique(state)) <= {0, 1}


@pytest.mark.parametrize('name,value', [('xor_target_margin', 0), ('xor_target_margin', float('nan')),
                                       ('xor_rollout_steps', 1), ('undirected', True)])
def test_invalid_corrected_settings(name, value):
    config = configuration()
    config[name] = value
    with pytest.raises(ValueError):
        validate(config)


@pytest.mark.parametrize('mode', ['latent', 'inputs'])
def test_corrected_training_reload_and_verifier(tmp_path, mode):
    config = yaml.safe_load((HERE / f'xor_corrected_{mode}.yaml').read_text())
    config.update(neat_generations=3, neat_popsize=8, seed=1,
                  threads=2 if mode == 'inputs' else 1)
    config['progress_path'] = str(tmp_path / 'progress.json')
    conf = tmp_path / 'config.yaml'
    conf.write_text(yaml.safe_dump(config))
    env = dict(os.environ, MPLBACKEND='Agg')
    def run(script, *args):
        result = subprocess.run([sys.executable, str(HERE / script), *args],
                                cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout
    run('train.py', '--conf', str(conf))
    model = next((tmp_path / 'saved_models').iterdir())
    run('verify_xor.py', str(model))
    result = json.loads((model / 'verification.json').read_text())
    assert result['orders_checked'] == 24 and result['order_independent']
    assert result['solved'] == (result['clear_correct'] == 4)
    # Re-evaluation reproduces the saved optimizer score exactly.
    from evaluate_solution import load_solution
    saved = load_solution(model / 'solution_best.npy', 'NEAT')
    assert saved.fitness == pytest.approx(result['fitness'])
    history = json.loads((tmp_path / 'progress.json').read_text())['history']
    assert [row['generation'] for row in history] == [1, 2, 3]
    assert history[-1]['best_fitness'] == pytest.approx(result['fitness'])
    assert history[-1]['cases_passed'] == result['clear_correct']
    output = run('evaluate_solution.py', '--id', model.name, '--generate_animations', 'false')
    assert 'Corrected XOR:' in output
    assert 'Corrected XOR:' in run('check_ties.py', str(model))
