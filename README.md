# Edge of Stability on MNIST

Code for *An empirical study of the dynamics of Edge of Stability*, a Licence 3
internship report written under the supervision of Edouard Pauwels. The report
itself is in [`report.pdf`](report.pdf).

Gradient descent with a fixed step size $\eta$ is stable, classically, only
while the sharpness

$$S(x) = \lambda_{\max}\left(\nabla^2 L(x)\right)$$

stays below $2/\eta$. In practice it does not: $S$ rises until it reaches
$2/\eta$ and then hovers there, while the loss keeps decreasing
non-monotonically. This repository measures that phenomenon on MNIST with small
fully connected networks, and studies three questions:

- whether the Edge of Stability can be avoided by taking a small enough step
  size;
- what drives the sharpness during each phase, through the alignment of
  $\nabla S$ with $-\nabla L$ and the alignment of $\nabla L$ with the leading
  eigenspace of the Hessian;
- how the iterates sit on the level set $\{S = 2/\eta\}$.

Everything is matrix-free: the Hessian is never formed, only Hessian-vector
products, so a network with $10^5$ parameters is perfectly tractable.

## Installation

Python 3.9 or later.

```bash
git clone https://github.com/<your-account>/edge-of-stability.git
cd edge-of-stability

python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

MNIST is downloaded automatically into `data/` the first time an experiment
runs, and is not tracked by git.

To check that the installation works:

```bash
python -m eos.run --list-presets     # no training, lists the experiments
pytest                               # the test suite

# a real run, shrunk to about a minute, that exercises every stage:
# data, training, curvature, the recorded series and the figures
python -m eos.run --preset geometry_relu_1L \
    optim.iterations=200 data.n_train=500 measure.every=50 \
    measure.segment_points=5 output.run_name=smoke
```

That last command writes `results/smoke/`, containing `history.npz`, the
resolved `config.yaml` and the loss and segment figures. If those appear, the
pipeline works end to end and the full commands below differ only in scale.

## Running an experiment

Every experiment of the report is available as a named preset:

```bash
python -m eos.run --list-presets
python -m eos.run --preset phases_sweep
```

| preset | what it produces |
| --- | --- |
| `phases_sweep` | the two phases at three step sizes (Figure 1) |
| `phases_single` | the two phases at one step size (Figure 2) |
| `alignment_relu_1L` | the alignment of $\nabla S$ and the Rayleigh alignment (Figures 6 and 7) |
| `geometry_relu_1L` | the segment envelope and the principal plane (Figures 9 and 10) |
| `alignment_tanh_1L` | every measurement at one step size, with tanh activations (Figures 12 to 15) |

A run writes `history.npz`, the resolved `config.yaml` and its figures into
`results/<name>/`, so a result is always reproducible from its own output
directory.

Any field can be overridden on the command line, using the dotted paths of the
configuration file:

```bash
python -m eos.run --preset phases_sweep optim.iterations=2000
python -m eos.run --preset phases_single optim.learning_rates=0.5,0.4,0.3
python -m eos.run --config configs/geometry_relu_1L.yaml measure.every=50
```

Figures can be redrawn from a finished run without training again:

```bash
python -m eos.run --replot results/phases_sweep
```

## Reproducing the figures of the report

The commands below produce every figure that comes out of an experiment, that
is all of them except Figure 3 (sample MNIST digits), Figure 4 (the diagram of
the architecture) and Figure 8 (a schematic of the two hypotheses, drawn by
hand rather than measured). Approximate running times are for a laptop CPU;
they are dominated by the Hessian-vector products, not by the gradient steps.

**Sections 1 and 2, the two phases — Figures 1 and 2** (about 20 minutes)

```bash
python -m eos.run --preset phases_sweep
python -m eos.run --preset phases_single
```

**Section 3.2, given a training objective — Figure 5** (about 2 hours)

```bash
python scripts/target_sweep.py --lrs 0.3 0.2 0.13 0.1 --target 0.001 \
    --out results/target_sweep
```

Each run stops as soon as the training loss reaches $10^{-3}$. The series are
written to `summary.json`, so the figures can be redrawn, or the entry
criterion changed, without training again:

```bash
python scripts/replot_target_sweep.py --out results/target_sweep \
    --target 0.001 --eos-tolerance 0.02
```

**Section 4, the dynamics — Figures 6 and 7** (about 3 hours)

```bash
python -m eos.run --preset alignment_relu_1L

python scripts/align_grid.py --results results/alignment_relu_1L \
    --bottom alignment --eos-tolerance 0.005
python scripts/align_grid.py --results results/alignment_relu_1L \
    --bottom rayleigh --eos-tolerance 0.005
```

**Section 5, the geometry — Figures 9 and 10** (about 1 hour, plus 25 minutes
per principal plane)

```bash
python -m eos.run --preset geometry_relu_1L

python scripts/geometry.py --results results/geometry_relu_1L \
    --lrs 1 0.7 0.5 0.4 --only-row --rows 2
python scripts/pca_geometry.py --results results/geometry_relu_1L \
    --lrs 1 0.7 --grid-resolution 80
```

**Appendix B, tanh activations — Figures 12 to 15** (about 30 minutes)

```bash
python -m eos.run --preset alignment_tanh_1L

python scripts/align_grid.py --results results/alignment_tanh_1L \
    --lrs 0.2 --layout side --bottom alignment --eos-tolerance 0.005
python scripts/align_grid.py --results results/alignment_tanh_1L \
    --lrs 0.2 --layout side --bottom rayleigh --eos-tolerance 0.005
python scripts/geometry.py --results results/alignment_tanh_1L \
    --lrs 0.2 --only-row
python scripts/pca_geometry.py --results results/alignment_tanh_1L \
    --lrs 0.2 --grid-resolution 80 --eos-tolerance 0.005
```

Figure 11, the objective figure of the appendix, uses a target of $10^{-2}$
rather than $10^{-3}$, and its own set of step sizes:

```bash
python scripts/target_sweep.py --activation tanh --lrs 0.22 0.2 0.16 0.12 \
    --target 0.01 --max-steps 15000 --out results/target_sweep_tanh
```

## How much to measure

Each measurement flag costs extra Hessian-vector products, so a run should
switch on only what its figure needs. Per measurement step, roughly:

| flag | cost |
| --- | --- |
| `sharpness` | `sharpness_iters` products, 20 by default |
| `rayleigh` | one more product |
| `grad_sharpness` | about three more, and a third-order backward pass |
| `segment_sharpness` | multiplied by `segment_points` — by far the costliest |

The two power-iteration budgets differ on purpose. The sharpness is a Rayleigh
quotient, stationary at the true eigenvector, so its error is second order in
the eigenvector error and 20 iterations suffice. The sharpness gradient
consumes the eigenvector itself, where the error is only first order, so it
gets `eigenvector_iters = 50`.

## Layout

```
eos/                the library
  config.py         nested dataclasses, mirrored one-to-one by the YAML files
  data.py           MNIST, as a single in-memory batch
  models.py         the parametrised MLP
  metrics.py        MSE loss and accuracy
  hessian.py        Hessian-vector products, power iteration, grad S, alignments
  trainer.py        the gradient-descent loop, and every measurement along it
  history.py        the recorded series, and saving and loading them
  plotting.py       one function per panel, a figure is a list of panel names
  presets.py        the experiments of the report, by name
  run.py            the command line
  analysis/         the principal plane of a trajectory
configs/            the presets, written out as YAML
scripts/            the figures of the report
tests/              pytest; most of it runs without PyTorch
notebooks/demo.ipynb   a short walkthrough
```

A configuration is a nested dataclass and a YAML file is its exact image, so
`results/<name>/config.yaml` is always a readable record of what was run.

## Tests

```bash
pytest                                              # everything
pytest tests/test_config.py tests/test_presets.py   # the fast ones
```

The configuration, preset, history and plotting tests need only NumPy,
matplotlib and PyYAML, and run in a second. The curvature tests check the
Hessian-vector products against finite differences and the power iteration
against a dense `eigvalsh`; together with the training tests they need PyTorch
and take a few minutes.
