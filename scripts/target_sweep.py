#!/usr/bin/env python3
"""Given a training objective, is the Edge of Stability reached before it?

Runs gradient descent at several step sizes from a common initialisation and
stops each run the moment the training loss falls below a target. For each run
it records the loss and the sharpness, reports the final training accuracy, and
says whether the sharpness reached 2/eta before the objective was met.

This is the experiment of section 3.2. The training loop is written out here
rather than taken from :class:`eos.trainer.Trainer`, which has no notion of a
loss target.

    python scripts/target_sweep.py --lrs 0.3 0.2 0.13 0.1 --target 0.001
    python scripts/target_sweep.py --activation tanh --lrs 0.22 0.2 0.16 0.12 \\
        --target 0.01 --max-steps 15000 --out results/target_tanh

The figures can be redrawn from the saved series, without retraining, with
``scripts/replot_target_sweep.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eos.config import DataConfig, ModelConfig  # noqa: E402
from eos.data import load_data  # noqa: E402
from eos.hessian import HessianOperator, power_iteration, trainable  # noqa: E402
from eos.metrics import accuracy, build_criterion  # noqa: E402
from eos.models import build_model  # noqa: E402
from eos.plotting import COLOURS  # noqa: E402


def eos_entry_step(steps, sharps, threshold, tolerance=0.02, persistence=3):
    """First step whose sharpness reaches ``(2/eta) * (1 - tolerance)`` and
    stays there for ``persistence`` consecutive measurements.

    The tolerance matters: the sharpness plateaus a little *below* 2/eta rather
    than crossing it cleanly, so a strict test either fires late on a noise
    excursion above the plateau or never fires at all.
    """
    target = threshold * (1.0 - tolerance)
    above = [s >= target for s in sharps]
    n = len(above)
    for i in range(n):
        need = min(persistence, n - i)
        if all(above[i : i + need]):
            return steps[i]
    return None


def run_one(lr, target, max_steps, every, iters, train, activation, seed):
    """One trajectory, stopped as soon as the loss reaches ``target``."""
    model = build_model(
        ModelConfig(hidden_sizes=[128], activation=activation),
        train.inputs.shape[1],
        train.targets.shape[1],
        seed=seed,
    )
    params = trainable(model)
    criterion = build_criterion()
    optimizer = torch.optim.SGD(params, lr=lr)

    def loss_fn():
        return criterion(model(train.inputs), train.targets)

    steps, losses, sharps = [], [], []
    eigenvector = None
    threshold = 2.0 / lr
    started = time.time()

    for k in range(max_steps + 1):
        if k % every == 0:
            operator = HessianOperator(loss_fn, params)
            value, eigenvector = power_iteration(operator, iters, v0=eigenvector)
            with torch.no_grad():
                current = float(criterion(model(train.inputs), train.targets))
            steps.append(k)
            losses.append(current)
            sharps.append(value)
            if k % (every * 200) == 0:
                print(
                    f"  eta={lr:<5g} step {k:>7d}  L={current:.5e}  S={value:8.4f}"
                    f"  S/(2/eta)={value / threshold:.3f}"
                    f"  [{time.time() - started:.0f}s]",
                    flush=True,
                )
            if current <= target:
                break
        optimizer.zero_grad(set_to_none=True)
        loss_fn().backward()
        optimizer.step()

    with torch.no_grad():
        outputs = model(train.inputs)
    return {
        "lr": lr,
        "steps": steps,
        "loss": losses,
        "sharpness": sharps,
        "final_loss": losses[-1],
        "final_step": steps[-1],
        "final_accuracy": accuracy(outputs, train.labels),
        "threshold": threshold,
        "reached_target": losses[-1] <= target,
        "seconds": round(time.time() - started, 2),
    }


def draw(runs, target, path, title, colours=None):
    """Loss on the left, sharpness on the right, one curve per step size."""
    fig, (ax_loss, ax_sharp) = plt.subplots(1, 2, figsize=(13, 5))
    marked = False
    for j, run in enumerate(runs):
        i = colours[j] if colours else j
        c = COLOURS[i % len(COLOURS)]
        ax_loss.plot(run["steps"], run["loss"], color=c, linewidth=2,
                     label=f"η = {run['lr']:g}")
        ax_sharp.plot(run["steps"], run["sharpness"], color=c, linewidth=2,
                      label=f"η = {run['lr']:g}")
        ax_sharp.axhline(run["threshold"], color=c, linestyle="--", linewidth=2,
                         label="Stability threshold 2/η" if j == 0 else None)
        if run["eos_step"] is not None:
            ax_sharp.axvline(
                run["eos_step"], color=c, linestyle=":", linewidth=2,
                label="Sharpness reaches 2/η" if not marked else None,
            )
            ax_loss.axvline(run["eos_step"], color=c, linestyle=":", linewidth=2)
            marked = True

    ax_loss.axhline(target, color="black", linestyle=":", linewidth=2,
                    label=f"Loss objective {target:g}")
    ax_loss.set_yscale("log")
    ax_loss.set_title("Training loss")
    ax_loss.set_xlabel("Iteration")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(fontsize=9)

    ax_sharp.set_yscale("log")
    ax_sharp.set_title("Sharpness λ_max(∇²L)")
    ax_sharp.set_xlabel("Iteration")
    ax_sharp.set_ylabel("Sharpness")
    ax_sharp.legend(fontsize=9)

    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path}")


def summarise(runs, tolerance, persistence):
    print("\n" + "=" * 94)
    print(f"tolerance {tolerance:.1%}, persistence {persistence}")
    print(f"{'η':>7} {'2/η':>9} {'steps':>9} {'final loss':>12} {'final acc':>10} "
          f"{'max S':>9} {'maxS/(2/η)':>11}  EoS before target?")
    print("-" * 94)
    for run in runs:
        top = max(run["sharpness"])
        verdict = (f"YES at {run['eos_step']}"
                   if run["eos_step"] is not None else "no")
        if not run["reached_target"]:
            verdict += "   (TARGET NOT REACHED)"
        print(f"{run['lr']:>7g} {run['threshold']:>9.3f} {run['final_step']:>9d} "
              f"{run['final_loss']:>12.4e} {100 * run['final_accuracy']:>9.2f}% "
              f"{top:>9.4f} {top / run['threshold']:>11.3f}  {verdict}")
    print("=" * 94)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--lrs", type=float, nargs="+", default=[0.3, 0.2, 0.13, 0.1])
    parser.add_argument("--target", type=float, default=1e-3)
    parser.add_argument("--max-steps", type=int, default=400_000)
    parser.add_argument("--every", type=int, default=50,
                        help="measure every N gradient steps")
    parser.add_argument("--iters", type=int, default=50,
                        help="power iterations per measurement")
    parser.add_argument("--activation", choices=["relu", "tanh"], default="relu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default="./data")
    parser.add_argument("--out", type=Path, default=Path("results/target_sweep"))
    parser.add_argument("--eos-tolerance", type=float, default=0.02)
    parser.add_argument("--eos-persistence", type=int, default=3)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    train, _ = load_data(DataConfig(root=args.data, n_test=0), seed=args.seed)

    print(f"target loss {args.target:g}   step sizes {args.lrs}")
    runs = []
    for lr in args.lrs:
        print(f"\n=== eta = {lr:g}  (2/eta = {2 / lr:.3f}) ===")
        run = run_one(lr, args.target, args.max_steps, args.every, args.iters,
                      train, args.activation, args.seed)
        run["eos_step"] = eos_entry_step(
            run["steps"], run["sharpness"], run["threshold"],
            args.eos_tolerance, args.eos_persistence,
        )
        runs.append(run)
        print(f"  stopped at step {run['final_step']}  L={run['final_loss']:.5e}  "
              f"accuracy={100 * run['final_accuracy']:.2f}%  "
              f"EoS at {run['eos_step'] if run['eos_step'] is not None else 'never'}")

    title = f"{args.activation}_1L, objective {args.target:g}"
    draw(runs, args.target, args.out / "all_step_sizes.png", title)
    for i, run in enumerate(runs):
        tag = f"{run['lr']:g}".replace(".", "p")
        draw([run], args.target, args.out / f"eta_{tag}.png", title, colours=[i])

    summarise(runs, args.eos_tolerance, args.eos_persistence)
    with open(args.out / "summary.json", "w") as handle:
        json.dump(runs, handle, indent=2)
    print(f"\nraw series -> {args.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
