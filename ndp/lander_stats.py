"""What is the lander actually doing? Regrows a saved run and flies it N times, without video.
Prints reward, episode length and how often each action was chosen.
Usage (from the ndp folder): python lander_stats.py <training config.yaml> saved_models/<Model ID> [N]"""
import sys, yaml, numpy as np, networkx as nx, gymnasium as gym
from collections import Counter
sys.path.insert(0, '.')
import train_backend
from train_backend import train_model, fitness_functional
from NDP import propagate_features

config = yaml.safe_load(open(sys.argv[1]))
run_dir = sys.argv[2].rstrip('/')
N = int(sys.argv[3]) if len(sys.argv) > 3 else 10

train_backend.CMAES = lambda c, f: (None, None, False, None)   # set up only, don't train
train_backend.NEAT = lambda c, f: (None, None, False, None)
train_model(config)

sol = np.load(run_dir + "/solution_best.npy", allow_pickle=True)
sol = sol.item() if sol.dtype == object else sol
config["_path"], config["nb_episode_evals"], config["_keep_graph"] = run_dir, 1, True
fitness_functional(config)(sol)                     # regrow the network with the training code
G = config["_last_graph"]
W = nx.to_numpy_array(G)
steps = nx.diameter(G.to_undirected()) + config["network_thinking_time_extra_rollout"]
outs = config["output_nodes"] if config.get("initial_graph") == "embryo" else list(range(len(G) - config["action_dim"], len(G)))
names = ["nothing", "left engine", "main engine", "right engine"]

print(f"\nGrown network: {len(G)} nodes, {G.number_of_edges()} edges\n")
all_actions, rewards, lengths, ties = Counter(), [], [], 0
env = gym.make(config["environment"])
for ep in range(N):
    obs, _ = env.reset(seed=ep)
    s, done, total, t, acts = np.zeros(len(G)), False, 0.0, 0, Counter()
    while not done:
        x = np.append(np.asarray(obs, float), 1.0) if config.get("bias_input") else np.asarray(obs, float)
        s[:len(x)] = x
        s = propagate_features(s, W, steps, config["recurrent_activation_function"], config["additive_update"],
                               x if config["persistent_observation_rollout"] else None)
        out = s[outs]
        ties += int(np.sort(out)[-1] - np.sort(out)[-2] < 1e-6)   # top two outputs (nearly) equal
        a = int(np.argmax(out)); acts[a] += 1
        obs, r, term, trunc, _ = env.step(a); total += r; t += 1; done = term or trunc
    all_actions += acts; rewards.append(total); lengths.append(t)
    print(f"episode {ep}: reward {total:8.1f} | {t:4d} steps | " + ", ".join(f"{names[k]} {v}" for k, v in sorted(acts.items())))
env.close()
tot = sum(all_actions.values())
print(f"\nmean reward {np.mean(rewards):.1f} (min {np.min(rewards):.1f}, max {np.max(rewards):.1f}) | mean length {np.mean(lengths):.0f} steps")
print("actions overall: " + ", ".join(f"{names[k]} {100*v/tot:.0f}%" for k, v in sorted(all_actions.items())))
print(f"steps where the top two outputs tied: {100*ties/tot:.0f}%")