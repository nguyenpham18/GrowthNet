"""Strict check of a saved NDP XOR solution (CMA-ES or NEAT; 1-node or embryo start;
directed edges, bigger embeddings, node IDs).
Usage (from the ndp folder):  python check_ties.py saved_models/<Model ID>

It regrows the saved solution with the SAME fitness code used in training, then prints both
output values for each XOR input. Strict scoring: an answer counts only if the correct output
is larger by more than 1e-6 (ties and rounding-noise wins count as wrong).
"""
import sys, re, yaml
import numpy as np, networkx as nx, torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, '.')
import train_backend
from NDP import propagate_features
from train_backend import train_model, fitness_functional

run_dir = sys.argv[1].rstrip('/')
saved = open(run_dir + '/config.yml').read()

def saved_value(key):
    """Read one simple setting from the run's saved config.yml (None if it isn't there)."""
    m = re.search(rf'^{key}:\s*(.+?)\s*$', saved, re.M)
    return yaml.safe_load(m.group(1)) if m else None

# Start from the authors' XOR config, then copy the settings that change how the network grows
config = yaml.safe_load(open('experiments_paper/XOR/run_experiment.yaml'))
for key in ['seed', 'optimizer', 'initial_graph', 'undirected', 'node_embedding_size', 'node_ids',
            'number_of_growth_cycles', 'coevolve_initial_embeddings', 'bias_input', 'fitness', 'softmax_temperature', 'node_time']:
    v = saved_value(key)
    if v is not None:
        config[key] = v
config['seed'] = config['seed'] if config['seed'] is not None else 0

# Run their setup code without training
train_backend.CMAES = lambda c, f: (None, None, False, None)
train_backend.NEAT = lambda c, f: (None, None, False, None)
train_model(config)

# Regrow with the training code itself, and keep the grown network
sol = np.load(run_dir + '/solution_best.npy', allow_pickle=True)
sol = sol.item() if sol.dtype == object else sol
config['_keep_graph'] = True
their_fitness = fitness_functional(config)(sol)
G, state, ids = config['_last_graph'], config['_last_state'], config.get('_last_ids')

embryo = config.get('initial_graph') == 'embryo'
outs = config['output_nodes'] if embryo else [len(G) - 2, len(G) - 1]
print(f"\nOptimizer: {config['optimizer']} | start: {'embryo' if embryo else '1 node'} | "
      f"{'directed' if G.is_directed() else 'undirected'} | embedding size {config['node_embedding_size']} | "
      f"node IDs {'on' if ids is not None else 'off'} | bias {'on' if config.get('bias_input') else 'off'} | "
      f"score: {config.get('fitness') or 'argmax'}")
print(f"{len(G)} nodes, {G.number_of_edges()} edges | NDP score = {their_fitness}\n")

# Re-run their XOR forward pass, printing both outputs (activity is not reset between inputs, like theirs)
W = nx.to_numpy_array(G)
steps = nx.diameter(G.to_undirected()) + config['network_thinking_time_extra_rollout']
s = np.zeros(len(G)); strict = 0; soft = 0
T = config.get('softmax_temperature', 0.1)
for x, y in zip([(0, 0), (0, 1), (1, 0), (1, 1)], [0, 1, 1, 0]):
    x_in = np.append(x, 1.0) if config.get('bias_input') else np.array(x, dtype=float)  # bias input is always 1
    s[:len(x_in)] = x_in
    s = propagate_features(s, W, steps, config['recurrent_activation_function'],
                           config['additive_update'], x_in)
    o0, o1 = s[outs[0]], s[outs[1]]
    ok = (o1 - o0 if y == 1 else o0 - o1) > 1e-6
    strict += ok
    z = np.array([o0, o1]) / T
    p_right = np.exp(z[y] - z.max()) / np.exp(z - z.max()).sum()
    soft += p_right
    print(f"x={x} want {y} | out0={o0:+.17f} out1={o1:+.17f} | diff={o1 - o0:+.2e} | "
          f"argmax={int(np.argmax([o0, o1]))} | strict {'OK' if ok else 'WRONG'} | softmax p(correct)={p_right:.3f}")
print(f"\nstrict score (ties count as wrong) = {strict}/4")
print(f"softmax score (sum of p(correct), temperature {T}) = {soft:.3f}/4")
print("output-node embeddings:", np.round(state[outs[0]], 8), np.round(state[outs[1]], 8))
if ids is not None:
    print("output-node IDs:       ", ids[outs[0]].astype(int), ids[outs[1]].astype(int))