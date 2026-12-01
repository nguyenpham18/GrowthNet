"""Opt-in XOR protocol with bias, fixed roles, independent cases and margin fitness.

The original NDP protocol remains unchanged. Roles are fixed metadata, separate
from either learned latent state or binary input provenance.
"""
from itertools import permutations
import copy
import numpy as np
import networkx as nx
import torch

from NDP import propagate_features, predict_new_nodes, add_new_nodes
from neat_core import rule_nets
from node_states import input_reachability, validate_node_state

INPUTS = ((0, 0), (0, 1), (1, 0), (1, 1))
TARGETS = (0, 1, 1, 0)
ROLE_WIDTH = 6  # input 0, input 1, constant bias, hidden, output 0, output 1


def validate(config):
    validate_node_state(config)
    if config['environment'] != 'XOR_gate' or config['optimizer'] != 'NEAT':
        raise ValueError('The corrected XOR protocol requires XOR_gate and NEAT')
    if config.get('initial_graph') != 'embryo' or config['undirected'] or not config['node_based_growth'] or config['binary_connectivity']:
        raise ValueError('Corrected XOR requires a directed, weighted, node-growth embryo')
    if config['node_pairs_based_growth'] or config['edge_based_growth'] or config['probabilistic_growth']:
        raise ValueError('Corrected XOR supports only node_based_growth')
    if not np.isfinite(config.get('xor_target_margin', .05)) or not 0 < config.get('xor_target_margin', .05) < 2:
        raise ValueError('xor_target_margin must be finite and between 0 and 2')
    steps = config.get('xor_rollout_steps', 8)
    if not isinstance(steps, int) or steps < 2:
        raise ValueError('xor_rollout_steps must be an integer >= 2')
    if not config['maximise']:
        raise ValueError('Corrected XOR margin fitness must be maximized')
    if config['visualise_network']:
        raise ValueError('Use run_corrected.py for corrected XOR reports; legacy network animation is unsupported')
    if config['initial_embeddings_random'] or not config['shared_intial_graph_bool']:
        raise ValueError('Corrected comparisons require deterministic development')


def prepare(config):
    validate(config)
    config.update(input_nodes=[0, 1], bias_node=2, hidden_nodes=[3], output_nodes=[4, 5],
                  initial_network_size=6, min_network_size=6, observation_dim=2, action_dim=2)
    if config.get('node_state_mode', 'latent') == 'input_reachability':
        config['node_embedding_size'] = 2  # Bias is a role, not an original XOR input.
    config['rule_input_width'] = config['node_embedding_size'] + ROLE_WIDTH
    config['nb_params_coevolve_initial_embeddings'] = 6 * config['node_embedding_size'] if config['coevolve_initial_embeddings'] else 0
    config.setdefault('xor_target_margin', .05)
    config.setdefault('xor_rollout_steps', 8)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(6))
    graph.add_edges_from([(source, 3) for source in [0, 1, 2]])
    graph.add_edges_from([(3, target) for target in [4, 5]])
    graph.add_edges_from([(2, target) for target in [4, 5]])
    graph.add_edges_from((node, node) for node in range(6))
    nx.set_edge_attributes(graph, 1., 'weight')
    config['shared_intial_graph'] = graph


def role_features(graph, state, config):
    roles = np.zeros((len(graph), ROLE_WIDTH))
    for row, node in enumerate(graph.nodes):
        column = (config['input_nodes'].index(node) if node in config['input_nodes'] else
                  2 if node == config['bias_node'] else
                  4 + config['output_nodes'].index(node) if node in config['output_nodes'] else 3)
        roles[row, column] = 1
    return np.concatenate([state, roles], axis=1)


def grow(individual, config):
    graph = copy.deepcopy(config['shared_intial_graph'])
    discrete = config.get('node_state_mode', 'latent') == 'input_reachability'
    state = (input_reachability(graph, config['input_nodes']) if discrete else
             np.asarray(individual.init_emb, dtype=float).reshape(6, -1) if config['coevolve_initial_embeddings'] else
             np.ones((6, config['node_embedding_size'])))
    growth, transform, weight = rule_nets(individual, config)
    protected = config['input_nodes'] + [config['bias_node']] + config['output_nodes']
    for _ in range(config['number_of_growth_cycles']):
        if discrete:
            state = input_reachability(graph, config['input_nodes'])
        else:
            undirected = graph.to_undirected()
            diameter = nx.diameter(undirected) if nx.is_connected(undirected) else int(np.sqrt(len(graph)))
            state = propagate_features(state, nx.to_numpy_array(graph), diameter + config['network_thinking_time_extra_growth'],
                                       config['recurrent_activation_function'], config['additive_update'],
                                       feature_transformation_model=transform)
        decisions = np.atleast_1d(predict_new_nodes(growth, role_features(graph, state, config), config['rule_input_width']))
        decisions[protected] = False
        graph, state = add_new_nodes(graph, config, state, None, decisions, True, False)
        features = role_features(graph, state, config)
        edges = list(graph.edges)
        if edges:
            queries = np.asarray([np.concatenate([features[a], features[b]]) for a, b in edges])
            values = weight(torch.as_tensor(queries, dtype=torch.float64)).numpy().reshape(-1)
            for (a, b), value in zip(edges, values):
                graph[a][b]['weight'] = float(value)
        if config['prunning_phase']:
            graph.remove_edges_from([(a, b) for a, b, data in graph.edges(data=True)
                                     if abs(data['weight']) <= config['prunning_threshold']])
        if discrete:
            state = input_reachability(graph, config['input_nodes'])
    return graph, state


def evaluate_graph(graph, config, order=(0, 1, 2, 3)):
    """Evaluate each truth-table row from zero; input and bias values stay clamped."""
    weights = nx.to_numpy_array(graph)
    cases = []
    for index in order:
        state = np.zeros(len(graph))  # Deliberately INSIDE the truth-table loop.
        state[config['input_nodes']] = INPUTS[index]
        state[config['bias_node']] = 1.
        for _ in range(config['xor_rollout_steps']):
            state = np.tanh(weights.T @ state)
            state[config['input_nodes']] = INPUTS[index]
            state[config['bias_node']] = 1.
        values = state[config['output_nodes']]
        if not np.isfinite(values).all():
            raise ValueError('Non-finite XOR outputs')
        target = TARGETS[index]
        margin = float(values[target] - values[1 - target])
        cases.append({'input': list(INPUTS[index]), 'target': target,
                      'outputs': values.tolist(), 'margin': margin,
                      'passes': bool(margin >= config['xor_target_margin'])})
    return cases


def margin_fitness(cases, target_margin):
    """Signed margin objective [-4,4]. Ties earn zero, not a correct-answer point."""
    return float(sum(np.clip(case['margin'] / target_margin, -1., 1.) for case in cases))


def verify_graph(graph, config):
    cases = evaluate_graph(graph, config)
    expected = {tuple(case['input']): case['outputs'] for case in cases}
    order_independent = True
    for order in permutations(range(4)):
        for case in evaluate_graph(graph, config, order):
            if not np.allclose(case['outputs'], expected[tuple(case['input'])], rtol=0, atol=1e-12):
                order_independent = False
    passed = sum(case['passes'] for case in cases)
    return {'protocol': 'corrected', 'target_margin': config['xor_target_margin'],
            'fitness': margin_fitness(cases, config['xor_target_margin']),
            'clear_correct': passed, 'min_margin': min(case['margin'] for case in cases),
            'orders_checked': 24, 'order_independent': order_independent,
            'solved': passed == 4 and order_independent, 'cases': cases}


def fitness_function(config, render=False):
    if config.get('xor_objective') == 'temporal_probability':
        from train_distributions import distribution_fitness
        return distribution_fitness(config)
    def fitness(individual):
        graph, _ = grow(individual, config)
        cases = evaluate_graph(graph, config)
        score = margin_fitness(cases, config['xor_target_margin'])
        if render:
            print(f"Corrected XOR: {sum(c['passes'] for c in cases)}/4 pass margin {config['xor_target_margin']}; margin fitness {score:.6f}")
        return score
    return fitness


def train_corrected(config):
    from optimizers import NEAT
    prepare(config)
    best, centroid, stopped, logger = NEAT(config, fitness_function(config))
    config['nb_trainable_parameters'] = len(best.init_emb) + sum(
        len(rule.connections) for rule in (best.growth, best.transform, best.weight) if rule is not None)
    return best, centroid, stopped, logger
