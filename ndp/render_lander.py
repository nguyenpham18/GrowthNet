"""Record a LunarLander video of a saved run, without retraining.
Usage (from the ndp folder): python render_lander.py <training config.yaml> saved_models/<Model ID>"""
import sys, yaml, numpy as np
sys.path.insert(0, '.')
import train_backend
from train_backend import train_model, fitness_functional

config = yaml.safe_load(open(sys.argv[1]))            # the yaml you trained with
run_dir = sys.argv[2].rstrip('/')

train_backend.CMAES = lambda c, f: (None, None, False, None)   # set up only, don't train
train_backend.NEAT = lambda c, f: (None, None, False, None)
train_model(config)

config["_path"] = run_dir           # video goes to <run>/env_renders/
config["nb_episode_evals"] = 1      # one landing
sol = np.load(run_dir + "/solution_best.npy", allow_pickle=True)
sol = sol.item() if sol.dtype == object else sol
fitness_functional(config, render=True, solution_id="best")(sol)