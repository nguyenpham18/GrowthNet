# Lineage NDP: details

Quick start and results: [main README](../README.md). Run folders under `runs/` are not in the
repository.

## Lineage NDP (lineage IDs, parent regularisation, plateau-driven growth)

`lineage_ndp.py` is the developmental model.
`lunar_lander.py` trains it on Lunar Lander (and XOR as a seconds-long sandbox) and plays the result.

```sh
python lunar_lander.py train --state discrete --minutes 20
python lunar_lander.py play --run trained/discrete-v2   # opens the game window
python lunar_lander.py play --gif      # writes landing.gif to the run folder
python lunar_lander.py train --task xor --generations 80 --popsize 64
```

Each run writes `runs/lineage/<task>-<timestamp>/` with `champion.pkl`, `log.csv`,
`summary.json`, `training.png` and `lineage.txt` (every cell's lineage ID, parent, birth
cycle and tag). Lunar Lander needs `pip install swig "gymnasium[box2d]"`.

| Piece | What it does |
| --- | --- |
| Lineage ID + timestamp | Founders are `I0..`, `B`, `H`, `O0..`. A daughter born from `P` in growth cycle `t` is `P.t`, so `H.1.3` was born in cycle 3 from the cell born in cycle 1 from `H`. Each cell stores parent, birth cycle and depth. |
| Identity tag | A 4-number vector per cell. Founder tags are evolved; a daughter gets the parent's tag plus a change from the evolved division rule, which sees the birth timestamp. |
| Parent regularisation | Each cycle a daughter's tag and its inherited synapses are pulled toward the parent's by `rho0 * exp(-age / tau)`, with `age = now - birth`. This is one proximal step on `0.5 * rho * |daughter - parent|^2`. A newborn is therefore close to a duplicate of its parent (nearly neutral for the policy) and differentiates as it ages. |
| Chemoaffinity wiring | Synapse weight = evolved rule of `(tag_a, tag_b, tag_a * tag_b)`. The product term lets wiring depend on how two identities match, without per-synapse genes. |
| Complexity-aware loss | `fitness = reward - lam * (interneurons + 0.05 * synapses)`. |
| Plateau controller | *Explore* (`lam = 0`) until performance plateaus, then *consolidate* (`lam` ramps up) so networks shrink. When performance is flat and the networks have stopped shrinking, the *next iteration* starts: one more growth cycle is unlocked and `lam` returns to 0. After the target is reached it only compresses. |

Only interneurons divide, up to `max_hidden`. Sensory, bias and motor cells are fixed.
The network is updated twice per game step and the action is the most active motor
cell. With `lateral_synapses: False` (the default) there are no hidden-to-hidden,
self or backward connections, so the grown network is feedforward and has no memory
between steps; setting it to `True` adds hidden-to-hidden and self connections. Evolution reuses `neat_core.py`
with a gentler mutation and rank-based fitness sharing. Training episodes change every
generation; the champion is chosen on ten fixed held-out episodes and then scored on
100 unseen ones.

### First Lunar Lander result (16 Nov 2026, one seed)

`runs/lineage/lunar-20261116-200002`: population 200, 4 training episodes per genome,
326 generations in 4 minutes on 9 workers. The champion scores a mean of 231.5 on 100
unseen episodes (std 108, 91% of episodes at 200 or more, worst episode -347).

The champion never divided: it is the embryo (one interneuron, 50 synapses), so this
run shows the lineage-tag wiring and the direct sensory-to-motor synapses solving the
task, not growth. The controller unlocked growth cycles 3 to 6 on plateaus, but
dividing genomes were not selected. Without the direct sensory-to-motor synapses two
earlier pilots stalled near -30 to -70. This is a single seed, not a comparison.

### Later changes and results (16 Nov 2026, one seed each)

Added after the first result: near-neutral division (a newborn is close to a copy of its
parent, and interneuron-to-motor drive is shared, `homeostatic_scaling`), size niches
(`--niches size`: genomes compete within their own network-size class), a one-hot birth
timestamp for the division rule, no interneuron-to-interneuron synapses by default, a
lesion test (interneuron-to-motor synapses silenced), and a discrete state
(`--state discrete`): 8-bit identity codes changed by bit flips, with
the parent pull expressed as a Hamming budget, plus the project's input-reachability
bits as wiring-rule inputs. `live_lander.py` shows the game, the growing network and
the training curves in one window.

Mean reward on 100 unseen episodes (share of episodes at 200 or more):

| Run | Network | Intact | Interneurons silenced |
| --- | --- | --- | --- |
| Continuous, growth protected (`...-grow5`) | 1 interneuron | 237.1 (84%) | -228.6 (0%) |
| | 4 (held-out champion) | 235.8 (83%) | -202.8 (0%) |
| | 24 | 269.8 (97%) | -248.3 (3%) |
| Discrete (`...-discrete`) | 1 interneuron | 172.4 (65%) | 172.4 (65%) |
| | 8 | 187.3 (71%) | 184.3 (70%) |
| | 12 (held-out champion) | 146.5 (64%) | -36.7 (34%) |
| | 24 | 148.8 (61%) | 124.4 (48%) |

Without direct sensor-to-motor synapses (`--no-reflex-arcs`) nothing landed: six study
runs and three later pilots stayed between about -190 and -50. Discrete XOR at
population 64 reached 4.0 of 4 on one of three seeds (2.97 on the other two).
These are single runs; differences between sizes are not established.

### Discrete-only lander (16 Nov 2026)

The lander is now trained and shown with discrete state only: 16-bit identity codes
changed by bit flips, a Hamming-budget parent pull, and input-reachability bits. Changes
that took discrete from about 70% to the mid-90s: at most four bit flips per child, a
hall of fame of the ten best held-out genomes returned to the population every
generation, 8 or 12 training episodes per genome once the champion passes 150 or 220, a
30-episode held-out check, and a final champion choice on 100 fresh episodes.

`trained/discrete-v2` (one seed, 25 minutes, 10 workers), re-tested with
`python retest.py trained/discrete-v2` on 500 episodes never used before:

| Network | Mean reward | Landed (200 or more) |
| --- | --- | --- |
| 2 hidden nodes (`champion.pkl`) | 267.0 | 96.6% (+-1.6) |
| 4 hidden nodes | 261.0 | 95.2% |
| 5 hidden nodes (the run's own pick) | 257.6 | 93.0% |
| 1 hidden node (never divided; same run) | 223.9 | 80.2% |

The 2-node network was promoted to champion after the re-test; on the run's 100-episode
test it scored 269.4 with 97% landed, and 172.9 with 69% when its hidden nodes were
silenced. Its daughter `H.3` differs from `H` in four bits and in its wiring. The run
never unlocked more than three growth cycles, so no large network was tried.
A second, fresh 500-episode set (`--seed-base 95000000`), used for no choice, gave 97.4%
for 2 hidden nodes, 95.2% for 4, 94.8% for 5, 82.6% for 1 and 91.0% for the 24-node
`trained/discrete-24`.
`lunar_lander.py save` copies a finished run into `trained/`; the viewer's
"Trained model" button shows the saved discrete run that lands most often.
