"""Developmental node state, independent of the optimizer and task rollout."""
import networkx as nx
import numpy as np


def validate_node_state(config):
    mode = config.get('node_state_mode', 'latent')
    if mode not in ('latent', 'input_reachability'):
        raise ValueError(f'Unknown node_state_mode: {mode}')
    if mode == 'input_reachability':
        if config.get('initial_graph') != 'embryo':
            raise ValueError('input_reachability requires initial_graph: embryo with fixed task input nodes')
        if 'Network' in config['environment']:
            raise ValueError('input_reachability requires a task with external inputs')
        for option in ('coevolve_initial_embeddings', 'initial_embeddings_random',
                       'NN_transform_node_embedding_during_growth'):
            if config[option]:
                raise ValueError(f'input_reachability requires {option}: false')
        if not config['node_based_growth']:
            raise ValueError('input_reachability currently requires node_based_growth: true')


def input_reachability(graph, input_nodes):
    """Return binary [node, original input] state in graph node iteration order.

    A bit is 1 iff a structural path exists from that input to the node,
    including the zero-length path to itself. Directed edges follow their
    direction. Edge weights (including zero) do not affect structural reach.
    Recompute from the current graph so pruning can clear previously set bits.
    """
    nodes = list(graph.nodes)
    rows = {node: index for index, node in enumerate(nodes)}
    if not input_nodes or len(set(input_nodes)) != len(input_nodes):
        raise ValueError('input_nodes must contain distinct original task inputs')
    state = np.zeros((len(nodes), len(input_nodes)), dtype=np.uint8)
    for column, source in enumerate(input_nodes):
        if source not in rows:
            raise ValueError(f'Original input node {source} is missing from the graph')
        reachable = nx.descendants(graph, source) if graph.is_directed() else nx.node_connected_component(graph, source)
        for node in set(reachable) | {source}:
            state[rows[node], column] = 1
    return state
