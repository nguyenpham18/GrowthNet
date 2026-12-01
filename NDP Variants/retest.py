"""Re-fly saved networks on brand-new episodes: python retest.py trained/discrete-v2 [--episodes 500]"""
import argparse
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import lunar_lander as T

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--seed-base", type=int, default=90_000_000, help="first episode seed; change it for a fresh set")
    args = parser.parse_args()
    seeds = [args.seed_base + j for j in range(args.episodes)]       # default set: never used in training, selection or test
    with Pool(args.workers) as pool:
        target = Path(args.run)
        for path in [target] if target.is_file() else sorted(target.glob("champion*.pkl")):
            c = pickle.loads(path.read_bytes())
            r = np.array([x[0] for x in pool.map(T.evaluate, [(c["individual"], c["cfg"], "lunar", c["growth_cycles"], [s], 1000) for s in seeds])])
            p = float((r >= 200).mean())
            print(f"{path.name:<22} {c['hidden']:2d} hidden | mean {r.mean():6.1f} | landed {100 * p:5.1f}% "
                  f"(+-{196 * np.sqrt(p * (1 - p) / len(r)):.1f}) | worst {r.min():7.1f} | {c['cfg']['state']}, {c['cfg']['tag_size']} bits")
