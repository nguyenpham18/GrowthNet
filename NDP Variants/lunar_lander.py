"""Train and play the Lineage NDP on Lunar Lander (and XOR as a quick sandbox).

From the `NDP Variants` folder:

    ../../.venv/bin/python lunar_lander.py train --minutes 20
    ../../.venv/bin/python lunar_lander.py play                 # watch the latest champion land
    ../../.venv/bin/python lunar_lander.py play --gif           # save landing.gif instead of a window
    ../../.venv/bin/python lunar_lander.py train --task xor --generations 60

Evolution is gradient-free NEAT over the developmental rules and founder tags.
Checkpoints are pickles: load only runs you trained yourself.
"""
import argparse
import csv
import json
import pickle
import random
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import lineage_ndp as L
from neat_core import speciate, remove_stagnant

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs" / "lineage"
SAVED = HERE / "trained"            # permanent copies of finished runs worth keeping
TASKS = {
    "lunar": dict(n_in=8, n_out=4, target=200.0, min_delta=10.0, lam_max=0.4),
    "xor": dict(n_in=2, n_out=2, target=3.9, min_delta=0.05, lam_max=0.004),
}
XOR_CASES = (((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0))
_ENV = {}


# ---------------------------------------------------------------- tasks
def lunar_episode(policy, seed, max_steps=1000, env=None, frames=None):
    import gymnasium as gym
    if env is None:
        env = _ENV.get("lunar") or _ENV.setdefault("lunar", gym.make("LunarLander-v3"))
    observation, _ = env.reset(seed=int(seed))
    policy.reset()
    total = 0.0
    for _ in range(max_steps):
        observation, reward, terminated, truncated, _ = env.step(int(np.argmax(policy(observation))))
        total += reward
        if frames is not None:
            frames.append(env.render())
        if terminated or truncated:
            break
    return total


def xor_score(policy, margin=0.05):
    """Same signed-margin objective as xor_corrected.py: range [-4, 4], ties earn zero."""
    score = 0.0
    for x, target in XOR_CASES:
        policy.reset()
        for _ in range(4):
            out = policy(np.asarray(x, dtype=float))
        score += float(np.clip((out[target] - out[1 - target]) / margin, -1, 1))
    return score


def evaluate(job):
    """Grow one genome and score it. Returns raw reward and size; the penalty is applied by the caller."""
    ind, cfg, task, cycles, seeds, max_steps = job[:6]
    spec = TASKS[task]
    net = L.grow(ind, cfg, spec["n_in"], spec["n_out"], cycles)
    if len(job) > 6 and job[6]:
        # Lesion: silence every interneuron -> motor synapse, leaving only the direct reflexes.
        net.W[np.ix_(net.hidden, net.outputs)] = 0.0
    policy = L.Policy(net, cfg)
    if task == "xor":
        reward = xor_score(policy)
    else:
        reward = float(np.mean([lunar_episode(policy, s, max_steps) for s in seeds]))
    return reward, len(net.hidden), net.n_edges, net.complexity(cfg)


# ---------------------------------------------------------------- training
def train(args):
    spec = TASKS[args.task]
    cfg = dict(L.DEFAULTS, growth_cycles=args.growth_cycles, reflex_arcs=not args.no_reflex_arcs, parent_pull=args.parent_pull,
               state=args.state, tag_size=args.tag_size or 16)       # the lander is trained with discrete state only
    seed_genome = None
    if args.init_from:
        start_from = pickle.loads(Path(args.init_from).read_bytes())
        if start_from["cfg"].get("state") not in ("discrete", "defined"):
            raise SystemExit("--init-from must be a discrete champion")
        seed_genome = start_from["individual"]
        cfg = dict(start_from["cfg"], growth_cycles=args.growth_cycles)
    target = args.target_hidden
    if target:
        cfg["max_hidden"] = max(cfg["max_hidden"], target)
        cfg["growth_cycles"] = max(cfg["growth_cycles"], int(np.ceil(np.log2(target))))   # enough doublings to reach it
    random.seed(args.seed); np.random.seed(args.seed)
    run = RUNS / f"{args.task}-{datetime.now():%Y%m%d-%H%M%S}{'-' + args.label if args.label else ''}"
    run.mkdir(parents=True)
    trackers = L.make_trackers()
    if seed_genome is not None:
        # Register the loaded genome's genes so new mutations never reuse an innovation number.
        for rule in L.RULES:
            tracker = trackers[rule]
            for gene in getattr(seed_genome, rule).connections.values():
                tracker.history[(gene.in_node, gene.out_node)] = gene.innovation
            tracker.next_innovation = max(tracker.history.values(), default=-1) + 1
    population = [L.new_lineage_individual(trackers, cfg, spec["n_in"], spec["n_out"]) for _ in range(args.popsize)]
    if seed_genome is not None:
        # Warm start: half the population are mutated copies of the loaded lander.
        for slot in range(args.popsize // 2):
            child = pickle.loads(pickle.dumps(seed_genome))
            child.discrete = True
            if slot:
                L.mutate_lineage(child, trackers)
            population[slot] = child
    control = L.PlateauController(cfg["growth_cycles"], cfg["max_growth_cycles"], lam_max=0.0 if target else spec["lam_max"],
                                  min_delta=spec["min_delta"], target=spec["target"], window=args.window)
    validation_seeds = [10_000_000 + j for j in range(args.validation_episodes)]
    species, champion, by_size_champion, hall, rows, start = [], None, {}, [], [], time.time()
    print(f"Run folder: {run}\nTask {args.task} | population {args.popsize} | workers {args.workers}")

    with Pool(args.workers) as pool:
        for gen in range(args.generations):
            cycles, lam, phase = control.growth_cycles, control.lam, control.phase
            # Telling an 85% lander from a 97% one needs more episodes, so spend them once it can land.
            best_so_far = champion["validation"] if champion else -np.inf
            episodes = args.episodes * (3 if best_so_far >= 220 else 2 if best_so_far >= 150 else 1)
            seeds = [args.seed * 100_003 + gen * 101 + j for j in range(episodes)]
            results = pool.map(evaluate, [(ind, cfg, args.task, cycles, seeds, args.train_steps) for ind in population])
            for ind, (reward, hidden, edges, complexity) in zip(population, results):
                ind.reward, ind.hidden, ind.edges, ind.complexity = reward, hidden, edges, complexity
                ind.fitness = L.fitness_from(reward, complexity, lam)
                if target and hidden < target:
                    ind.fitness -= args.shortfall_cost * (target - hidden)       # must grow to the required size
                for r in L.RULES:
                    getattr(ind, r).fitness = ind.fitness
            ranked = sorted(population, key=lambda i: i.fitness, reverse=True)
            top = ranked[:max(3, args.popsize // 10)]
            size = np.mean([i.complexity for i in top])

            # Held-out check on fixed episodes: training episodes change every generation, so the
            # training reward is too noisy to pick a champion or to detect a plateau.
            candidates = ranked[:args.validate_top]
            for niche in L.size_niches(population):         # also the best genome of every network size
                best = max(niche.members, key=lambda i: i.fitness)
                if best not in candidates:
                    candidates.append(best)
            if args.task == "xor":
                scores = [c.reward for c in candidates]
            else:
                scores = [r[0] for r in pool.map(evaluate, [(c, cfg, args.task, cycles, validation_seeds, 1000) for c in candidates])]
            for cand, score in zip(candidates, scores):
                record = None
                key = L.size_niches([cand])[0].id
                weakest = min(hall, key=lambda r: r["validation"]) if len(hall) >= args.hall_size else None
                if key not in by_size_champion or score > by_size_champion[key]["validation"] or weakest is None or score > weakest["validation"]:
                    record = dict(individual=pickle.loads(pickle.dumps(cand)), cfg=cfg, task=args.task, growth_cycles=cycles,
                                  validation=float(score), hidden=cand.hidden, edges=cand.edges,
                                  complexity=float(cand.complexity), generation=gen)
                    # Hall of fame: the best genomes on the held-out episodes, kept for breeding and
                    # for the final choice of champion.
                    if (weakest is None or score > weakest["validation"]) and cand.hidden >= target:
                        if weakest is not None:
                            hall.remove(weakest)
                        hall.append(record)
                    if key not in by_size_champion or score > by_size_champion[key]["validation"]:
                        by_size_champion[key] = record
                    else:
                        record = None
                if record and cand.hidden < target:
                    record = None                       # kept per size, but cannot become the champion
                if record and (champion is None or score > champion["validation"] + 1e-9):
                    champion = record
                    (run / "champion.tmp").write_bytes(pickle.dumps(champion))
                    (run / "champion.tmp").replace(run / "champion.pkl")      # atomic, so a live viewer never reads half a file
            performance = float(np.mean(scores[:args.validate_top]))

            event = control.update(gen, performance, size)
            champ_val = champion["validation"] if champion else float("nan")      # none until a network reaches the required size
            rows.append(dict(generation=gen, phase=phase, best_reward=ranked[0].reward, top_reward=float(np.mean([i.reward for i in top])),
                             heldout_reward=performance,
                             mean_reward=float(np.mean([i.reward for i in population])), top_hidden=float(np.mean([i.hidden for i in top])),
                             top_edges=float(np.mean([i.edges for i in top])), top_complexity=float(size), lam=lam,
                             growth_cycles=cycles, iteration=control.iteration, champion_validation=champ_val,
                             champion_hidden=champion["hidden"] if champion else 0, species=len(species), seconds=time.time() - start))
            by_size = " ".join(f"{h}:{r:.0f}" for h, r in sorted(
                {h: max(i.reward for i in population if i.hidden == h) for h in {i.hidden for i in population}}.items()))
            if gen % args.print_every == 0 or event:
                print(f"gen {gen:4d} | train top {rows[-1]['top_reward']:8.2f} | held-out {performance:8.2f} | champion {champ_val:8.2f} "
                      f"| hidden {rows[-1]['top_hidden']:5.1f} edges {rows[-1]['top_edges']:6.1f} | {phase:<11} cycles {cycles} lam {lam:.3f} "
                      f"| best by size {by_size} | {time.time() - start:6.0f}s", flush=True)
            if event:
                why = {"consolidate": "performance plateau -> CONSOLIDATE: complexity pressure switched on",
                       "next_iteration": f"plateau and networks no longer shrinking -> NEXT ITERATION: growth cycle {event['growth_cycles']} unlocked, pressure off",
                       "compress": "target reached -> raise complexity pressure"}[event["kind"]]
                print(f"  >> {why} (gain {event['gain']:+.2f}, size change {event['size_change']:+.2f})", flush=True)
            with open(run / "log.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            if args.minutes and time.time() - start > args.minutes * 60:
                print("Time budget reached."); break
            if args.stop_when_solved and champion and champion["validation"] >= spec["target"] and gen - champion["generation"] >= args.stop_when_solved:
                print("Solved and no smaller champion found recently."); break
            if args.niches == "size":
                species = L.size_niches(population)
                population = L.reproduce(species, args.popsize, trackers, min_share=0.1)
                # Training episodes are few and change every generation, so a good genome can be
                # lost to one unlucky draw. Put the hall of fame back in: each member once as it
                # is and once mutated, plus extra mutated children of the champion.
                returning = []
                for record in hall:
                    returning.append(pickle.loads(pickle.dumps(record["individual"])))
                    child = pickle.loads(pickle.dumps(record["individual"])); L.mutate_lineage(child, trackers); returning.append(child)
                for _ in range(args.popsize // 20 if champion else 0):
                    child = pickle.loads(pickle.dumps(champion["individual"])); L.mutate_lineage(child, trackers); returning.append(child)
                for slot, ind in zip(random.sample(range(len(population)), min(len(returning), len(population) // 3)), returning):
                    population[slot] = ind
            else:
                species = remove_stagnant(speciate(population, species, args.species_threshold), limit=25)
                population = L.reproduce(species, args.popsize, trackers)

        if champion is None:
            raise SystemExit(f"No network reached {target} hidden nodes; nothing to test.")
        summary = dict(task=args.task, target_hidden=target, init_from=args.init_from, run=str(run), label=args.label, state=cfg["state"], tag_size=cfg["tag_size"], reflex_arcs=cfg["reflex_arcs"], parent_pull=cfg["parent_pull"], generations=len(rows), seconds=time.time() - start, seed=args.seed,
                       popsize=args.popsize, champion={k: v for k, v in champion.items() if k not in ("individual", "cfg")},
                       events=control.events, target=spec["target"])
        if args.task == "lunar":
            test_seeds = [20_000_000 + j for j in range(args.test_episodes)]
            def test(record, lesion=False):
                rewards = [r[0] for r in pool.map(evaluate, [(record["individual"], cfg, "lunar", record["growth_cycles"], [s], 1000, lesion)
                                                              for s in test_seeds])]
                return dict(episodes=len(rewards), mean=float(np.mean(rewards)), std=float(np.std(rewards)),
                            min=float(np.min(rewards)), landed_fraction=float(np.mean(np.array(rewards) >= 200)))

            # Final choice: the held-out score of a champion picked from thousands of candidates is
            # flattering, so re-fly the whole hall of fame on fresh episodes and keep the best.
            selection_seeds = [15_000_000 + j for j in range(args.selection_episodes)]
            finalists = [r for r in {id(r): r for r in hall + list(by_size_champion.values())}.values() if r["hidden"] >= target]
            for record in finalists:
                rewards = [r[0] for r in pool.map(evaluate, [(record["individual"], cfg, "lunar", record["growth_cycles"], [s], 1000)
                                                              for s in selection_seeds])]
                record["selection"] = float(np.mean(rewards))
                record["selection_landed"] = float(np.mean(np.array(rewards) >= 200))
            champion = max(finalists, key=lambda r: (r["selection_landed"], r["selection"]))
            (run / "champion.tmp").write_bytes(pickle.dumps(champion)); (run / "champion.tmp").replace(run / "champion.pkl")
            summary["champion"] = {k: v for k, v in champion.items() if k not in ("individual", "cfg")}
            print(f"\nFinal champion chosen on {args.selection_episodes} fresh episodes: {champion['hidden']} hidden nodes, "
                  f"mean {champion['selection']:.1f}, {100 * champion['selection_landed']:.0f}% landed")
            summary["test"] = test(champion)
            print(f"\nChampion on {args.test_episodes} unseen episodes: mean {summary['test']['mean']:.1f} "
                  f"(std {summary['test']['std']:.1f}), {100 * summary['test']['landed_fraction']:.0f}% scored >= 200")
            # Every network size, intact and with its interneurons silenced: is the grown part doing work?
            summary["by_size"] = []
            print("\nBest network of each size on the same unseen episodes (lesion = interneurons silenced):")
            for key, record in sorted(by_size_champion.items()):
                intact, lesioned = test(record), test(record, lesion=True)
                (run / f"champion_size{record['hidden']}.pkl").write_bytes(pickle.dumps(record))
                summary["by_size"].append(dict(hidden=record["hidden"], edges=record["edges"], generation=record["generation"],
                                               validation=record["validation"], intact=intact, lesioned=lesioned))
                print(f"  {record['hidden']:2d} interneurons, {record['edges']:3d} synapses | intact {intact['mean']:7.1f} "
                      f"({100 * intact['landed_fraction']:3.0f}% landed) | lesioned {lesioned['mean']:7.1f} ({100 * lesioned['landed_fraction']:3.0f}% landed)")
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    describe(champion, run)
    plot(run)
    return run


def describe(champion, run):
    spec = TASKS[champion["task"]]
    net = L.grow(champion["individual"], champion["cfg"], spec["n_in"], spec["n_out"], champion["growth_cycles"])
    lines = [f"Champion from generation {champion['generation']}: {len(net.hidden)} interneurons, {net.n_edges} synapses, "
             f"{champion['growth_cycles']} growth cycles", "", f"{'lineage ID':<18}{'role':<8}{'parent':<14}{'born':>5}{'depth':>6}  tag"]
    for (cid, role, parent, birth, depth), tag in zip(net.lineage_table(), net.tags):
        code = "".join("1" if v > 0 else "0" for v in tag) if champion["cfg"].get("state") in ("discrete", "defined") else np.round(tag, 2).tolist()
        lines.append(f"{cid:<18}{role:<8}{parent:<14}{birth:>5}{depth:>6}  {code}")
    lines += ["", "cycle  interneurons  synapses  strongest parent pull"]
    lines += [f"{c:>5}{h:>14}{e:>10}{p:>23.3f}" for c, h, e, p in net.history]
    (run / "lineage.txt").write_text("\n".join(lines) + "\n")
    return net


def plot(run):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    rows = list(csv.DictReader(open(run / "log.csv")))
    summary = json.loads((run / "summary.json").read_text())
    g = [int(r["generation"]) for r in rows]
    col = lambda k: [float(r[k]) for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    axes[0].plot(g, col("top_reward"), label="top 10% (training episodes)", alpha=.5)
    axes[0].plot(g, col("heldout_reward"), label="top genomes (held-out episodes)", alpha=.7)
    axes[0].plot(g, col("champion_validation"), label="champion (held-out episodes)")
    axes[0].axhline(summary["target"], color="gray", ls=":", label="solved")
    axes[0].set_ylabel("reward"); axes[0].legend(loc="lower right")
    axes[1].plot(g, col("top_hidden"), label="interneurons")
    axes[1].plot(g, [e / 10 for e in col("top_edges")], label="synapses / 10")
    axes[1].set_ylabel("network size"); axes[1].legend(loc="upper left")
    axes[2].plot(g, col("lam"), label="complexity weight lam")
    axes[2].plot(g, [c / 10 for c in col("growth_cycles")], label="growth cycles / 10")
    axes[2].set_ylabel("controller"); axes[2].set_xlabel("generation"); axes[2].legend(loc="upper left")
    for event in summary["events"]:
        for ax in axes:
            ax.axvline(event["generation"], color={"next_iteration": "tab:green", "consolidate": "tab:orange"}.get(event["kind"], "tab:red"), alpha=.4, ls="--")
    axes[0].set_title(f"Lineage NDP on {summary['task']}  (orange: consolidate, green: next iteration, red: compress)")
    fig.tight_layout(); fig.savefig(run / "training.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------- play
def latest_run(task="lunar"):
    runs = sorted(p for p in RUNS.glob(f"{task}-*") if (p / "champion.pkl").exists())
    if not runs:
        raise SystemExit("No trained run found. Train first: lunar_lander.py train")
    return runs[-1]


def play(args):
    import gymnasium as gym
    run = Path(args.run) if args.run else latest_run()
    champion = pickle.loads((run / "champion.pkl").read_bytes())
    net = describe(champion, run)
    policy = L.Policy(net, champion["cfg"])
    print(f"Run {run.name}: network grown from the saved genome has {len(net.hidden)} interneurons and {net.n_edges} synapses")
    env = gym.make("LunarLander-v3", render_mode="rgb_array" if args.gif else "human")
    frames, rewards = [], []
    for episode in range(args.episodes):
        rewards.append(lunar_episode(policy, args.seed + episode, env=env, frames=frames if args.gif else None))
        print(f"episode {episode + 1}: reward {rewards[-1]:.1f} ({'landed' if rewards[-1] >= 200 else 'not a clean landing'})")
    env.close()
    print(f"mean reward {np.mean(rewards):.1f}")
    if args.gif:
        from PIL import Image
        images = [Image.fromarray(f).resize((300, 200)) for f in frames[::3]]
        images[0].save(run / "landing.gif", save_all=True, append_images=images[1:], duration=60, loop=0)
        picks = np.linspace(0, len(frames) - 1, 8).astype(int)
        Image.fromarray(np.hstack([np.asarray(Image.fromarray(frames[i]).resize((300, 200))) for i in picks])).save(run / "landing_strip.png")
        print(f"Saved {run / 'landing.gif'} and landing_strip.png")


def save(args):
    """Copy a finished run into the permanent `trained/` folder (runs/ is scratch space)."""
    import shutil
    run = Path(args.run) if args.run else latest_run()
    if not (run / "summary.json").exists():
        raise SystemExit(f"{run.name} has not finished: no summary.json")
    target = SAVED / (args.name or run.name)
    if target.exists():
        raise SystemExit(f"{target} already exists; choose another --name")
    shutil.copytree(run, target)
    test = json.loads((target / "summary.json").read_text())["test"]
    print(f"Saved to {target}\n100 unseen episodes: mean {test['mean']:.1f}, {100 * test['landed_fraction']:.0f}% landed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--task", choices=TASKS, default="lunar")
    t.add_argument("--generations", type=int, default=400)
    t.add_argument("--minutes", type=float, default=0, help="wall-clock budget (0 = none)")
    t.add_argument("--popsize", type=int, default=120)
    t.add_argument("--episodes", type=int, default=3, help="training episodes per genome per generation")
    t.add_argument("--train-steps", type=int, default=500, help="step cap for training episodes")
    t.add_argument("--validation-episodes", type=int, default=30)
    t.add_argument("--selection-episodes", type=int, default=100, help="fresh episodes used to pick the final champion")
    t.add_argument("--hall-size", type=int, default=10, help="best held-out genomes kept for breeding and final selection")
    t.add_argument("--test-episodes", type=int, default=100)
    t.add_argument("--growth-cycles", type=int, default=2)
    t.add_argument("--validate-top", type=int, default=2, help="genomes per generation checked on held-out episodes")
    t.add_argument("--window", type=int, default=15, help="generations per plateau window")
    t.add_argument("--species-threshold", type=float, default=4.0)
    t.add_argument("--stop-when-solved", type=int, default=0, help="stop N generations after the last champion once solved")
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--no-reflex-arcs", action="store_true", help="embryo without direct sensory -> motor synapses, so capacity must be grown")
    t.add_argument("--parent-pull", type=float, default=L.DEFAULTS["parent_pull"], help="parent-regularisation strength at birth (0 = off)")
    t.add_argument("--tag-size", type=int, default=0, help="identity code width in bits (default 16)")
    t.add_argument("--state", choices=("defined", "discrete"), default="defined",
                   help="defined: every state bit has a fixed meaning (reachability, role, lineage), nothing learned per cell; "
                        "discrete: adds a learned 16-bit latent code per cell")
    t.add_argument("--target-hidden", type=int, default=0, help="require networks to grow at least this many hidden nodes")
    t.add_argument("--shortfall-cost", type=float, default=15.0, help="fitness lost per missing hidden node")
    t.add_argument("--init-from", help="discrete champion .pkl to warm-start half the population from")
    t.add_argument("--niches", choices=("size", "neat"), default="size", help="protect genomes by grown network size, or by NEAT rule distance")
    t.add_argument("--label", default="", help="suffix for the run folder")
    t.add_argument("--print-every", type=int, default=5)
    p = sub.add_parser("play")
    p.add_argument("--run", help="run folder (default: latest lunar run)")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=30_000_000)
    p.add_argument("--gif", action="store_true", help="save landing.gif instead of opening a window")
    v = sub.add_parser("save", help="keep a finished run permanently in trained/")
    v.add_argument("--run", help="run folder (default: latest lunar run)")
    v.add_argument("--name", help="folder name under trained/ (default: the run's name)")
    args = parser.parse_args()
    {"train": train, "play": play, "save": save}[args.command](args)
