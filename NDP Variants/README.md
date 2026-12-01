# NDP Variants

Lunar Lander quick start and results: [main README](../README.md). This file has the details.
Commands below that use `.venv/bin/python` refer to the original workspace; with your own
environment active, use `python`. Run folders under `runs/` are not in the repository.

Gradient-free Neural Developmental Programs (NDP), optimized with CMA-ES or NEAT.
NEAT evolves the local rules that grow a task network; it does not use backpropagation.

## Corrected XOR experiment

The corrected runner prints a simple results chart directly in the terminal and
opens a live graph before training. It updates after every generation and stays open when training finishes. To view your latest results
**without running training again**, from **BioTech NDP**:

```sh
.venv/bin/python "GrowthNet/NDP Variants/run_corrected.py" --show-latest
```

The top live plots show cases passing the margin check; the bottom plots show
margin fitness (not accuracy). The case count can temporarily drop when a model
with a better total margin score becomes the best candidate. A line reaching four cases is a provisional result;
the saved model is still verified on all 24 input orders. Closing the window does
not stop training. Use `--no-live` for only a final graph, or `--no-open` for
terminal-only results. Detailed logs are still saved, but their
paths no longer clutter the normal progress output.


The original experiments remain unchanged. The opt-in corrected protocol adds:

- A constant input fixed at 1 during task rollout, enabling a nonzero answer to `(0, 0)`.
- Six fixed node-role indicators: input 0, input 1, bias, hidden, output 0, output 1.
  These are metadata supplied to the growth/weight rules, separate from developmental state.
  Discrete node state still has only two original-input reachability bits; the bias is not a third task input.
- A fresh zero activity vector for each truth-table case, with task inputs and bias clamped at every step.
- Signed margin fitness: each case contributes `clip(correct-output margin / 0.05, -1, 1)`.
  The total ranges from -4 to 4. A tie contributes zero; this objective is **not an accuracy count**.
- Verification of every input in all 24 input orders. `solved: true` requires every margin
  to be at least 0.05 and outputs to remain the same across orders.

From **BioTech NDP**, run a matched three-seed comparison:

```sh
.venv/bin/python "GrowthNet/NDP Variants/run_corrected.py"
```

Defaults: seeds 1–5; 150 generations; population 64; one worker. Both variants
receive exactly 9,600 training evaluations per seed, without early stopping.
Tests run first. For a short check or a larger study:

```sh
.venv/bin/python "GrowthNet/NDP Variants/run_corrected.py" --generations 10 --popsize 24 --seeds 1 2 3
.venv/bin/python "GrowthNet/NDP Variants/run_corrected.py" --generations 200 --popsize 64 --seeds 1 2 3 4 5 --skip-tests
```

Outputs are under `NDP Variants/runs/corrected/<timestamp>/`: `summary.csv`,
`summary.json`, `corrected_results.png`, per-seed training logs/checkpoints, and
`verification.json` with the exact four output pairs and margins. A failed-to-solve
run is recorded as unsolved; execution success never implies XOR success.

To train a single corrected variant from `GrowthNet/NDP Variants`:

```sh
../../.venv/bin/python train.py --conf xor_corrected_latent.yaml
../../.venv/bin/python train.py --conf xor_corrected_inputs.yaml
../../.venv/bin/python verify_xor.py saved_models/MODEL_ID
```

The known XOR network in the tests only validates the evaluator. Training starts
from randomly initialized NEAT rule genomes; no XOR weights or answers are injected
into genomes or node-role metadata. All optimization remains gradient-free.

The original `run_all.py` continues to run the baseline protocol. Its old results
are not directly comparable to the new margin fitness. Use `run_corrected.py` for
the new protocol. Legacy network animations are not supported by this new path;
the corrected runner produces the multi-seed result graph instead.

## Run everything with one command

From the `GrowthNet` folder, using the existing workspace environment:

```sh
../.venv/bin/python "NDP Variants/run_all.py"
```

This runs the tests, then trains and evaluates the vanilla NDP+NEAT baseline,
matched latent-state variant, and discrete-input variant. It also checks XOR
output ties. Defaults are 10 generations, population 24, seed 1, and one worker;
animations are disabled. Each experiment gets a separate output directory.

For a longer run:

```sh
../.venv/bin/python "NDP Variants/run_all.py" --generations 427 --popsize 150
```

Results go into `NDP Variants/runs/<timestamp>/`, including model checkpoints,
logs, `summary.csv`, and `summary.json`. The runner stops and records the error
if any step fails. Use `--skip-tests` to omit tests on subsequent runs, or
`--threads 2` to use two evaluation workers.

## Run locally

From the BioTech NDP workspace, use the installed environment:

```sh
source .venv/bin/activate
cd "GrowthNet/NDP Variants"
```

Run the original single-seed NDP with continuous latent node state and NEAT:

```sh
python train.py --conf xor_neat.yaml --generations 10 --popsize 24 --seed 1
```

For a comparison using the same directed embryo, two state coordinates, growth
cycles, population size, and evaluation budget:

```sh
python train.py --conf xor_neat_latent.yaml --generations 10 --popsize 24 --seed 1
python train.py --conf xor_neat_inputs.yaml --generations 10 --popsize 24 --seed 1
```

Run these sequentially. Omit `--generations` and `--popsize` to use the configured
427 generations and population 150. The two comparison configs disable animation
and video and use one CPU worker. Change `threads` in YAML to enable multiprocessing.
The original `xor_neat.yaml` retains its original visualization settings.

The model ID is printed during training. Evaluate and inspect a saved run:

```sh
python evaluate_solution.py --id MODEL_ID --generate_animations false
python check_ties.py saved_models/MODEL_ID
```

Saved models, effective configuration, and fitness logs are in `saved_models/MODEL_ID/`.
NEAT checkpoints contain Python objects; load only trusted training artifacts.
The best model also occupies the legacy centroid slot, since NEAT has no centroid.

## Node-state representations

`node_state_mode` selects the developmental representation. Existing configurations
without the key default to `latent`.

| Mode | Node state | Evolved NEAT rules | Initial state |
| --- | --- | --- | --- |
| `latent` | Continuous vector of size `node_embedding_size` | Growth, state transform, edge weight | Evolved when `coevolve_initial_embeddings: true` |
| `input_reachability` | Binary vector, one coordinate per original task input | Growth and edge weight | Computed from graph topology |

For `input_reachability`, coordinate j is 1 if a structural path from input j to
the node exists. With two inputs, `[1, 0]` means only the first input reaches it;
`[1, 1]` means both do. The vector describes input provenance, not current input
values, activation magnitude, or an encoding learned from examples. Input nodes
include their own zero-length path. Directed paths follow edge direction; all
existing edges count regardless of weight, including zero. Removing an edge by
pruning can clear bits. Cycles are supported.

Vectors are recomputed from the current graph before growth, after adding nodes,
and after pruning. Children therefore receive exact binary reachability vectors,
not averaged parent embeddings. There is no evolved initial embedding or learned
state-transform genome in this mode. Mutation, crossover, and speciation operate
only on the active growth and weight genomes. The rule networks themselves retain
continuous connection weights, evolved by NEAT without gradients.

Required discrete-state settings:

```yaml
optimizer: NEAT
node_state_mode: input_reachability
initial_graph: embryo
node_based_growth: true
coevolve_initial_embeddings: false
initial_embeddings_random: false
NN_transform_node_embedding_during_growth: false
```

The state width is derived from the number of task inputs. The embryo establishes
fixed input/output identities, with one initial hidden node. Only hidden nodes
(including their descendants) divide. Boolean-gate embryos use two input and two
output nodes; vector Gym tasks derive their dimensions from the environment.
Graph-only objectives without external task inputs cannot use this representation.

Both representations use NDP's existing growth and task-fitness pipeline. The
continuous activity used when the grown network processes a task observation is
unchanged; the replacement concerns developmental node state.

In a connected undirected graph, every node can reach every input, so all vectors
become identical. Directed cycles can likewise make provenance identical across
nodes. This is a property of reachability. The matched examples use directed
graphs, but retain NDP's existing growth topology rules. The two fixed output nodes
can still have symmetric states: use the tie diagnostic and multiple seeds before
interpreting XOR fitness as successful learning.

## Verification

From this `NDP Variants` folder:

```sh
python -m pytest -q
```

Tests cover source identities and direction, cycles, disconnected nodes, pruning,
binary state after division, absence of learned state in the discrete mode,
gradient-free evolution, and training/save/reload equivalence for both modes.
Short successful runs verify execution; they do not establish convergence or a
performance advantage for either representation.

## Visual results

Every `run_all.py` run now creates `results.png` (scores, learning curves, and XOR answers)
and `training.gif` (a replay of recorded training progress) in its results folder.

To visualize your latest completed run without training again, from **BioTech NDP**:

```sh
.venv/bin/python "GrowthNet/NDP Variants/visualize_results.py"
```

Open the printed PNG or GIF path to view it. The report distinguishes the reported
fitness from answers with a clear output margin, so ties are not mistaken for learning.

### Reopen a live training window

The runner opens it automatically. If you close it while training is still running,
open a second terminal and run this from **BioTech NDP**, replacing RUN_DIRECTORY
with the active timestamp folder:

```sh
.venv/bin/python "GrowthNet/NDP Variants/live_training.py" "RUN_DIRECTORY"
```

`progress.json` snapshots contain real per-generation measurements and are replaced
atomically so the display cannot read a half-written update. No simulated progress
or interpolation is used.

## Temporal decision distributions (recurrent dynamics)

The original corrected XOR reports measure outputs after exactly eight updates.
They do **not** establish fixed-point convergence or long-run correctness.
The longer evaluation below holds both inputs and bias=1 fixed, resets each case
independently, discards a burn-in, and counts class-0, class-1, and tied decisions.
These are temporal frequencies from a deterministic trajectory, not softmax
probabilities or independent random trials. Oscillation is allowed; chaos is not
assumed or diagnosed.

From the `BioTech NDP` directory, evaluate saved corrected checkpoints:

```bash
.venv/bin/python "GrowthNet/NDP Variants/evaluate_dynamics.py"
```

Default: latest completed corrected comparison, all discrete seeds. Add
`--variants inputs latent` for both, `--seeds 1` for one seed, or `--run-dir PATH`
for a specific comparison. Each input discards 1,000 updates and samples between
10,000 and 50,000 further updates. Six separate 1,000-sample windows must agree
within total-variation tolerance 0.02 for decision frequencies and both output
activation histograms, for three consecutive checks. This is an empirical
stopping rule, not a guarantee of asymptotic convergence. Budget exhaustion is
reported as unresolved. Ties never silently become class 0. The downstream
choice is the unique most frequent binary decision; a tie or dominating tie
category yields no answer. Fixed-point/short-period diagnostics inspect the
last 2,048 full node states, separately from histogram stability.

Each model gets a four-input figure: decision-frequency bars, activation
histograms, recent output traces, and cumulative decision frequencies. Raw
sampled outputs are saved in NPZ files and settings/results in JSON.

### Evolve using those distributions

```bash
.venv/bin/python "GrowthNet/NDP Variants/train_distributions.py" --generations 20 --popsize 24 --seed 1
```

This separate experiment defaults to the discrete representation. Use
`--variant latent` for a matched latent comparison. Default training samples
4,096 updates per input after a 512-update burn-in, with a fixed sample budget
for every candidate. Fitness is the sum of empirical P(correct) across the four
inputs (0..4); ties earn zero. For example, [.8,.7,.9,1] gives fitness 3.4.
This fitness directly drives NEAT selection and reproduction. There is no
fixed-point requirement, softmax conversion, or reward for chaos itself.
After training, the saved best program gets a longer independent-duration
check using the settings above. Results go into `runs/distributions/` with
`distributions.png`, `training.png`, checkpoint, config, samples and JSON.
This longer check uses the same four inputs and reset state; it is not a held-out
task or proof of robustness to different initial conditions. A single correct
histogram choice may still have substantial per-update error, so inspect
P(correct) and its worst-input value, not only majority correctness.

The first long-duration audit of the Nov 11 fixed-step checkpoints found only
1–2 of 4 stable correct histogram choices per discrete seed, despite all five
passing the eight-step protocol. These are different evaluation criteria.
Do not cite the original 5/5 result as long-run distributional success.

## Lineage NDP (lineage IDs, parent regularisation, plateau-driven growth)

`lineage_ndp.py` is a separate developmental model; the experiments above are unchanged.
`lunar_lander.py` trains it on Lunar Lander (and XOR as a seconds-long sandbox) and plays the result.

```sh
../../.venv/bin/python lunar_lander.py train --state discrete --minutes 20
../../.venv/bin/python lunar_lander.py play --run trained/discrete-v2   # opens the game window
../../.venv/bin/python lunar_lander.py play --gif      # writes landing.gif to the run folder
../../.venv/bin/python lunar_lander.py train --task xor --generations 80 --popsize 64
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
