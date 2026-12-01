import copy
import random
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import torch
import yaml

from NDP import add_new_nodes
from neat_core import (RULES, InnovationTracker, new_individual, rule_nets,
                       mutate_ind, mate, speciate, reproduce)
from node_states import input_reachability, validate_node_state
import train_backend

NDP_DIR = Path(__file__).resolve().parents[1]


def test_reachability_tracks_sources_direction_cycles_and_pruning():
    graph = nx.DiGraph()
    graph.add_nodes_from(range(7))
    graph.add_edges_from([(0, 2), (1, 3), (2, 4), (3, 4), (4, 5), (5, 4)])
    expected = [[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 1], [0, 0]]
    np.testing.assert_array_equal(input_reachability(graph, [0, 1]), expected)
    # Zero and negative weights still represent structural paths.
    nx.set_edge_attributes(graph, -2, 'weight')
    graph[0][2]['weight'] = 0
    np.testing.assert_array_equal(input_reachability(graph, [0, 1]), expected)
    graph.remove_edge(3, 4)
    expected[4] = expected[5] = [1, 0]
    np.testing.assert_array_equal(input_reachability(graph, [0, 1]), expected)


def test_undirected_components_and_graph_row_order():
    graph = nx.Graph()
    graph.add_nodes_from([9, 2, 5, 7])
    graph.add_edges_from([(9, 5), (2, 5)])
    np.testing.assert_array_equal(input_reachability(graph, [9, 2]),
                                  [[1, 1], [1, 1], [1, 1], [0, 0]])
    with pytest.raises(ValueError, match='missing'):
        input_reachability(graph, [99])


def test_growth_recomputes_binary_state_instead_of_averaging():
    graph = nx.DiGraph()
    graph.add_nodes_from(range(3))
    graph.add_edge(0, 2, weight=1)
    state = input_reachability(graph, [0, 1])
    config = {'node_state_mode': 'input_reachability', 'input_nodes': [0, 1],
              'binary_connectivity': False}
    graph, state = add_new_nodes(graph, config, state, None,
                                np.array([False, False, True]), True, False)
    assert len(graph) == 4
    np.testing.assert_array_equal(state[3], [1, 0])
    assert state.dtype == np.uint8
    assert set(np.unique(state)) <= {0, 1}
    np.testing.assert_array_equal(state, input_reachability(graph, [0, 1]))


@pytest.mark.parametrize('mode', ['latent', 'input_reachability'])
def test_neat_evolution_uses_only_active_rules(mode):
    random.seed(7)
    trackers = {key: InnovationTracker() for key in RULES}
    latent = mode == 'latent'
    population = [new_individual(trackers, 2, n_init=10 if latent else 0,
                                 evolve_transform=latent) for _ in range(8)]
    for index, ind in enumerate(population):
        ind.fitness = index
        for key in RULES:
            if getattr(ind, key) is not None:
                getattr(ind, key).fitness = index
    child = mate(population[0], population[1])
    mutate_ind(child, trackers)
    children = reproduce(speciate(population, [], 3.0), 8, trackers)
    assert len(children) == 8
    for ind in [child, *children]:
        assert (ind.transform is not None) == latent
        assert len(ind.init_emb) == (10 if latent else 0)
        growth, transform, weight = rule_nets(ind, {
            'growth_model_last_layer_activated': False,
            'transform_model_last_layer_activated': True,
            'mlp_weight_values_last_layer_activated': True})
        states = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
        output = growth(states)
        assert output.shape == (2, 1)
        assert not output.requires_grad
        assert weight(torch.ones(2, 4)).shape == (2, 1)
        if latent:
            assert transform(states).shape == (2, 2)
        else:
            assert transform is None


@pytest.mark.parametrize('option,value', [
    ('initial_graph', None), ('coevolve_initial_embeddings', True),
    ('initial_embeddings_random', True),
    ('NN_transform_node_embedding_during_growth', True),
    ('node_state_mode', 'typo'),
])
def test_invalid_state_settings_fail_early(option, value):
    config = yaml.safe_load((NDP_DIR / 'xor_neat_inputs.yaml').read_text())
    config[option] = value
    with pytest.raises(ValueError):
        validate_node_state(config)


@pytest.mark.parametrize('name', ['xor_neat_latent', 'xor_neat_inputs'])
def test_gradient_free_fitness_does_not_modify_genome_or_seed_graph(monkeypatch, name):
    config = yaml.safe_load((NDP_DIR / f'{name}.yaml').read_text())
    torch.set_default_dtype(torch.float64)
    def fail(*args, **kwargs):
        raise AssertionError('Gradient computation is forbidden in evolutionary NDP')
    monkeypatch.setattr(torch.Tensor, 'backward', fail)
    monkeypatch.setattr(torch.autograd, 'grad', fail)
    # Run the actual optimizer, including reproduction across generations.
    config.update(neat_popsize=8, neat_generations=3, threads=1,
                  print_every=1, seed=1)
    best, _, _, log = train_backend.train_model(config)
    assert len(log) == 3
    assert config['node_embedding_size'] == 2
    assert len(best.init_emb) == (10 if name.endswith('latent') else 0)
    assert (best.transform is None) == name.endswith('inputs')
    initial_graph = copy.deepcopy(config['shared_intial_graph'])
    genes = [[(key, c.weight, c.enabled) for key, c in rule.connections.items()]
             for rule in [best.growth, best.weight]]
    evaluate = train_backend.fitness_functional(config)
    assert evaluate(best) == evaluate(best) == best.fitness
    assert nx.utils.graphs_equal(initial_graph, config['shared_intial_graph'])
    assert genes == [[(key, c.weight, c.enabled) for key, c in rule.connections.items()]
                     for rule in [best.growth, best.weight]]


def test_fitness_recomputes_state_after_pruning(monkeypatch):
    config = yaml.safe_load((NDP_DIR / 'xor_neat_inputs.yaml').read_text())
    config.update(prunning_phase=True, prunning_threshold=2., number_of_growth_cycles=3)
    def no_training(config, fitness):
        ind = new_individual({k: InnovationTracker() for k in RULES},
                             config['node_embedding_size'], 0, evolve_transform=False)
        # Bias-only positive growth ensures every hidden node divides.
        for connection in ind.growth.connections.values():
            connection.weight = 1 if connection.in_node == 2 else 0
        return ind, ind, False, None
    monkeypatch.setattr(train_backend, 'NEAT', no_training)
    ind, *_ = train_backend.train_model(config)
    prediction_states = []
    original_predict = train_backend.predict_new_nodes
    def predict(model, state, width):
        prediction_states.append(state.copy())
        return original_predict(model, state, width)
    monkeypatch.setattr(train_backend, 'predict_new_nodes', predict)
    original_update = train_backend.update_weights
    def update(G, network_state, model, config):
        np.testing.assert_array_equal(network_state, input_reachability(G, config['input_nodes']))
        assert network_state.dtype == np.uint8
        return original_update(G, network_state, model, config)
    monkeypatch.setattr(train_backend, 'update_weights', update)
    train_backend.fitness_functional(config)(ind)
    assert len(prediction_states) == 3
    np.testing.assert_array_equal(prediction_states[0][2], [1, 1])
    # Every edge was pruned. Only each input's own identity remains next cycle.
    np.testing.assert_array_equal(prediction_states[1][:2], np.eye(2, dtype=np.uint8))
    assert not prediction_states[1][2:].any()


def test_reachability_width_comes_from_task_inputs(monkeypatch):
    config = yaml.safe_load((NDP_DIR / 'xor_neat_inputs.yaml').read_text())
    config.update(environment='CartPole-v1', node_embedding_size=99)
    monkeypatch.setattr(train_backend, 'dimensions_env', lambda name: (4, 2, False))
    def no_training(config, fitness):
        ind = new_individual({k: InnovationTracker() for k in RULES},
                             config['node_embedding_size'], 0, evolve_transform=False)
        return ind, ind, False, None
    monkeypatch.setattr(train_backend, 'NEAT', no_training)
    train_backend.train_model(config)
    assert config['input_nodes'] == [0, 1, 2, 3]
    assert config['hidden_nodes'] == [4]
    assert config['output_nodes'] == [5, 6]
    assert config['node_embedding_size'] == 4
    assert input_reachability(config['shared_intial_graph'], config['input_nodes']).shape == (7, 4)
