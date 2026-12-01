# GrowthNet: a discrete Lineage NDP that lands Lunar Lander

A neural network that grows from one hidden node, is shaped by evolution instead of
gradients, and lands the rocket in Gymnasium's `LunarLander-v3`. The saved champion has
**2 hidden nodes** and landed on **97.4%** (± 1.4) of 500 fresh episodes.

![The champion landing](NDP%20Variants/trained/discrete-v2/landing.gif)

"Landed" means an episode reward of 200 or more.

## Quick start

Needs Python 3.11 (the version tested).

```bash
git clone -b lineage-ndp-lunar-lander https://github.com/nguyenpham18/GrowthNet.git
cd "GrowthNet/NDP Variants"
python3.11 -m venv .venv
source .venv/bin/activate
pip install swig
pip install -r requirements.txt
```

Run every command below from the `NDP Variants` folder.

| What | Command |
| --- | --- |
| Watch the trained model land | `python lunar_lander.py play --run trained/discrete-v2` |
| Save it as a GIF instead | `python lunar_lander.py play --run trained/discrete-v2 --gif` |
| Game, network and graphs in one window | `python live_lander.py` |
| The 24-node network in that window | `python live_lander.py --run trained/discrete-24` |
| Reproduce the 97.4% | `python retest.py trained/discrete-v2/champion.pkl --seed-base 95000000` |
| Run the tests | `python -m pytest -q` |

Saved models are pickle files. Only load ones you trust.

## Train your own

```bash
python lunar_lander.py train --state discrete --popsize 240 --episodes 4 --generations 5000 --minutes 25 --workers 10 --label my-run
```

**Pass `--state discrete`.** It is the mode behind every result here. The command's default,
`--state defined`, is a newer mode with no learned per-node code; it runs, but it has not
been fully trained on the lander.

To watch training, open a second terminal and run `python live_lander.py --live`. Results go
to `runs/lineage/`, which git ignores. To keep one, see `python lunar_lander.py save --help`.

## How it works

1. **Start.** 8 sensors, a bias node, 1 hidden node `H` and 4 engine outputs, with direct
   sensor-to-engine connections.
2. **Grow.** In each growth cycle an evolved rule decides which hidden nodes divide. A
   daughter born from `H` in cycle 3 is called `H.3`, so its ID records its parent and birth time.
3. **Stay close to the parent.** Each node has a 16-bit code. The number of bits that may
   differ from the parent's is capped, and the cap loosens with age (4, 6, 7, 7, 7, 8 bits).
   Inherited connection weights are also pulled toward the parent's.
4. **Connect.** An evolved rule sets each connection's weight from the two nodes' codes and
   from which sensors can reach them.
5. **Evolve.** NEAT evolves the rules and the starting codes. Fitness is
   `reward - lambda * (hidden nodes + 0.05 * connections)`. When progress plateaus, a
   controller raises `lambda` to shrink networks or unlocks one more growth cycle.

"Discrete" describes the developmental codes. Connection weights and activations are still
real numbers. The codes are learned latent variables: single bits have no fixed meaning.
The network is feedforward and has no memory between steps.

## Results

500 episodes each (`--seed-base 95000000`), never used for training or for choosing a network:

| Network | Run | Mean reward | Landed |
| --- | --- | --- | --- |
| **2 hidden nodes (champion)** | `discrete-v2` | 269.9 | **97.4%** (± 1.4) |
| 4 hidden nodes | `discrete-v2` | 264.9 | 95.2% (± 1.9) |
| 5 hidden nodes (the run's own pick) | `discrete-v2` | 263.1 | 94.8% (± 1.9) |
| 1 hidden node (never divided) | `discrete-v2` | 227.2 | 82.6% (± 3.3) |
| 24 hidden nodes (growth required) | `discrete-24` | 258.8 | 91.0% (± 2.5) |

Ranges are 95% intervals over episodes. Silencing the champion's hidden nodes drops it from
97% to 69% on the run's 100 test episodes.

![Training curves](NDP%20Variants/trained/discrete-v2/training.png)

### Read these with care

- Each model comes from **one training seed**, so differences between sizes are not established.
- The 2-node network was promoted over the run's own pick using a different 500-episode
  set, where it scored 96.6%. The table uses a later, fresh set.
- The 1-node row is the best undivided network from the same run. It is not a separate
  run with growth switched off.
- `discrete-24` was warm-started from the `discrete-v2` champion and penalised for having
  fewer than 24 hidden nodes.
- Every attempt without direct sensor-to-engine connections failed to land. Parent
  regularisation has not been ablated in the final setup.

## Files

The lander is in [`NDP Variants`](NDP%20Variants/README.md), which does not import from `ndp/`
or `ndp-discrete/`.

| File | Purpose |
| --- | --- |
| `lineage_ndp.py` | The model: growth, lineage IDs, parent pull, size cost, plateau controller |
| `lunar_lander.py` | Train, play and save |
| `live_lander.py` | Live window |
| `retest.py` | Score saved networks on new episodes |
| `neat_core.py` | NEAT |
| `node_states.py` | Input-reachability bits |
| `growth_study.sh`, `discrete_study.sh` | Earlier training studies |
| `trained/` | The two saved runs |
| `tests_checks/` | Tests |

More detail and earlier lander results: [`NDP Variants/README.md`](NDP%20Variants/README.md).

## Credits

Built on Neural Developmental Programs (Najarro et al., 2023,
[enajx/NDP](https://github.com/enajx/NDP)) and NEAT (Stanley and Miikkulainen, 2002).
