# Team decision: representation and recurrent readout

## Initial investigation

Implemented temporal sampling with fixed inputs and bias, explicit ties,
activation histograms, decision frequencies, finite-window stability checks,
and separate fixed-point/period diagnostics. Implemented a separate NEAT
objective using the sum of empirical P(correct) over task inputs.

Observed results (November 11, 2026):
- Earlier eight-step check: discrete 5/5 seeds and latent 4/5 seeds passed.
- Long-duration audit of those discrete checkpoints: only 1–2 of four inputs
  per seed had stable correct histogram choices. The earlier claim cannot be
  extended to long-run dynamics.
- New distribution-trained discrete pilot: seed 1, 20 generations, 24 candidates,
  512 burn-in updates and 4,096 samples per input during training. Longer check:
  3/4 inputs have stable correct choices. [0,1] chooses the wrong class.
  [0,0] and [1,1] have approximately periodic tails yet correct decisions at
  every sampled update. This is a concrete example of useful changing activity.
- Pilot is not evidence of superiority over latent or a solved temporal XOR task.

Artifacts: `runs/distributions/20261111-121156-211633/summary.json` and
`distributions.png`. Audit artifacts:
`runs/corrected/20261111-113112-155894/dynamics/20261111-121021-791080/`.

## Shared comparison before choosing a representation

Keep embryo, node-role metadata, growth cycles, activation, input/bias clamping,
sample budgets, readout and optimizer settings fixed. Compare latent and
input-reachability representations over the same declared seed set. Equal
candidate counts do not guarantee equal compute: record runtime and network
size as well. Establish the budget before starting the comparison.

Report every input's empirical P(correct), worst-input P(correct), histogram
choice, tie fraction, stabilization status, elapsed time, and graph size.
Show uncertainty across seeds. Updates on one recurrent trajectory are
correlated; do not attach independent-binomial confidence intervals to them.
Use longer runs, separate time windows, and additional initial states to probe
sensitivity. Keep zero-reset evaluation as the clearly labeled baseline.
Do not require fixed points if the intended downstream task consumes a
stable decision distribution. Do not label irregular traces chaotic without
a dedicated dynamics analysis.

## Next week's decisions

Agree on one downstream readout (modal decision vs sampling a decision), the
required per-input reliability, treatment of ties/unresolved histograms, and
compute budget. A modal readout and a random draw from the temporal distribution
have different error rates; record the actual intended behavior.

Choose latent or discrete using matched results, reliability across seeds,
compute, network size and interpretability. If evidence is inconclusive, make
an explicit practical choice and keep the other as a baseline. Freeze the
chosen configuration and objective before the next benchmark.

Proposed next benchmark: three-input parity (eight cases), followed by
four-input parity (sixteen cases). It extends XOR and allows exhaustive input
verification. It requires generalizing the currently XOR-specific two-bit
state, roles, embryo and evaluator; do not run it through the XOR-only scripts
unchanged. For a subsequent temporal benchmark, design an explicit sequential
protocol rather than repeatedly resetting independent samples.
