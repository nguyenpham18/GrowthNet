"""Tie check for a saved NDP XOR solution (CMA-ES or NEAT).
Usage (from the ndp folder):  python check_ties.py saved_models/<Model ID>
Re-grows the saved NDP solution and prints both output values for each XOR input.
Honest scoring: an answer counts only if the right output is bigger by more than 1e-6.
"""
import sys, copy, yaml
import numpy as np, networkx as nx, torch
from NDP import propagate_features, predict_new_nodes, add_new_nodes, update_weights
from train_backend import bool_gates_fitness, developmental_models
from evaluate_solution import load_solution
from node_states import input_reachability

torch.set_default_dtype(torch.float64)
run_dir = sys.argv[1].rstrip('/')
# Training configurations include graph objects; only use trusted local checkpoints.
with open(run_dir + '/config.yml') as handle:
    config = yaml.load(handle, Loader=yaml.Loader)
if config['environment'] != 'XOR_gate':
    raise ValueError('check_ties.py is an XOR diagnostic')
if config.get('xor_protocol') == 'corrected':
    from verify_xor import verify_checkpoint
    result = verify_checkpoint(run_dir)
    print(f"Corrected XOR: {result['clear_correct']}/4 pass margin {result['target_margin']}; solved={result['solved']}")
    print(f"Order independent: {result['order_independent']} (24 orders)")
    for case in result['cases']:
        print(f"{case['input']} -> {case['target']}: margin={case['margin']:.6f}, pass={case['passes']}")
    sys.exit(0)

EMBRYO = config.get('initial_graph') == 'embryo'
DISCRETE = config.get('node_state_mode', 'latent') == 'input_reachability'
EMB = config['node_embedding_size']
sol = load_solution(run_dir + '/solution_best.npy', config['optimizer'])
growth, transform, weight = developmental_models(sol, config)
if DISCRETE:
    init_state = input_reachability(config['shared_intial_graph'], config['input_nodes'])
elif config['coevolve_initial_embeddings']:
    init_state = np.asarray(sol.init_emb if config['optimizer'] == 'NEAT'
                            else sol[:config['nb_params_coevolve_initial_embeddings']], dtype=float)
else:
    init_state = config.get('initial_network_state', np.ones((config['initial_network_size'], EMB)))
print(f"\nOptimizer: {config['optimizer']} | state: {config.get('node_state_mode', 'latent')}")

# ---- Developmental growth without drawing
G = copy.deepcopy(config['shared_intial_graph'])
state = init_state.reshape(-1, EMB)
for _ in range(config['number_of_growth_cycles']):
    d = nx.diameter(G.to_undirected()) if nx.is_connected(G.to_undirected()) else int(np.sqrt(len(G)))
    if DISCRETE:
        state = input_reachability(G, config['input_nodes'])
    else:
        state = propagate_features(state, nx.to_numpy_array(G), d + config['network_thinking_time_extra_growth'],
                                   config['recurrent_activation_function'], config['additive_update'],
                                   None, transform if config['NN_transform_node_embedding_during_growth'] else None)
    new = predict_new_nodes(growth, state, EMB)
    if EMBRYO:                                                   # only hidden nodes divide
        new = np.array(new, dtype=bool).reshape(-1)
        new[config['input_nodes'] + config['output_nodes']] = False
    G, state = add_new_nodes(copy.deepcopy(G), config, state, None, new, True, False)
    if len(G) > 1 and not config['binary_connectivity']:
        G = update_weights(G, state, weight, config)
    if config['prunning_phase']:
        G.remove_edges_from([(a, b) for a, b, data in G.edges(data=True)
                             if abs(data['weight']) <= config['prunning_threshold']])
        if DISCRETE:
            state = input_reachability(G, config['input_nodes'])

if len(G) < config['min_network_size']:
    print(f"{len(G)} nodes: too small, their fitness = {len(G) - config['min_network_size']}")
    sys.exit()
print(f"{len(G)} nodes, {G.number_of_edges()} edges | their fitness = {bool_gates_fitness(G, config)}\n")

# ---- Re-run their XOR evaluation loop, printing both outputs (state is not reset between inputs, like theirs)
W = nx.to_numpy_array(G)
steps = (nx.diameter(G.to_undirected()) if nx.is_connected(G.to_undirected()) else int(np.sqrt(len(G)))) + config['network_thinking_time_extra_rollout']
s = np.zeros(len(G)); honest = 0
for x, y in zip([(0, 0), (0, 1), (1, 0), (1, 1)], [0, 1, 1, 0]):
    s[:2] = x
    s = propagate_features(s, W, steps, config['recurrent_activation_function'],
                           config['additive_update'], np.array(x, dtype=float) if config['persistent_observation_rollout'] else None)
    o0, o1 = (s[config['output_nodes']] if EMBRYO else s[-2:])
    ok = (o1 - o0 if y == 1 else o0 - o1) > 1e-6
    honest += ok
    print(f"x={x} want {y} | out0={o0:+.17f} out1={o1:+.17f} | diff={o1 - o0:+.2e} | "
          f"argmax={int(np.argmax([o0, o1]))} | honest {'OK' if ok else 'WRONG'}")
print(f"\nhonest score (ties count as wrong) = {honest}/4")
out_ids = config['output_nodes'] if EMBRYO else [len(G) - 2, len(G) - 1]
print("output-node developmental state:", state[out_ids[0]], state[out_ids[1]])
