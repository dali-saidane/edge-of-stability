#!/usr/bin/env python3
"""Redraw the figures of section 3.2 from a saved sweep.

``target_sweep.py`` stores the full loss and sharpness series in
``summary.json``, so the entry-step detection and every figure can be redone
without retraining. Needs only matplotlib: no PyTorch, no MNIST.

    python scripts/replot_target_sweep.py --out results/target_sweep
    python scripts/replot_target_sweep.py --out results/target_sweep \
        --merge results/target_sweep_extra/summary.json --order 0.22 0.2 0.16 0.12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from eos.plotting import COLOURS  # noqa: E402


def eos_entry_step(steps, sharps, threshold, tolerance=0.02, persistence=3):
    """First step whose sharpness reaches ``(2/eta)*(1-tolerance)`` and holds.

    The tolerance is the point: the sharpness plateaus a little *below* 2/eta
    rather than crossing it, so a strict ``S >= 2/eta`` test fires late on a
    noise excursion above the plateau, or never.
    """
    target = threshold * (1.0 - tolerance)
    above = [s >= target for s in sharps]
    n = len(above)
    for i in range(n):
        need = min(persistence, n - i)
        if all(above[i : i + need]):
            return steps[i]
    return None


def draw(runs, target, path, title, colours=None):
    """Loss and sharpness side by side, styled exactly like eos.plotting."""
    fig, (axL, axS) = plt.subplots(1, 2, figsize=(13, 5))
    marked = False
    for j, r in enumerate(runs):
        i = colours[j] if colours else j
        c = COLOURS[i % len(COLOURS)]
        axL.plot(r["steps"], r["loss"], color=c, linewidth=2,
                 label=f"η = {r['lr']:g}")
        axS.plot(r["steps"], r["sharpness"], color=c, linewidth=2,
                 label=f"η = {r['lr']:g}")
        axS.axhline(r["threshold"], color=c, linestyle="--", linewidth=2,
                    label="Stability threshold 2/η" if j == 0 else None)
        if r["eos_step"] is not None:
            lab = "Sharpness reaches 2/η" if not marked else None
            axS.axvline(r["eos_step"], color=c, linestyle=":", linewidth=2,
                        label=lab)
            axL.axvline(r["eos_step"], color=c, linestyle=":", linewidth=2)
            marked = True

    axL.axhline(target, color="black", linestyle=":", linewidth=2,
                label=f"Loss objective {target:g}")
    axL.set_yscale("log")
    axL.set_title("Training loss")
    axL.set_xlabel("Iteration")
    axL.set_ylabel("Loss")
    axL.legend(fontsize=9)

    axS.set_yscale("log")
    axS.set_title("Sharpness λ_max(∇²L)")
    axS.set_xlabel("Iteration")
    axS.set_ylabel("Sharpness")
    axS.legend(fontsize=9)

    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/target_sweep")
    ap.add_argument("--target", type=float, default=1e-3)
    ap.add_argument("--eos-tolerance", type=float, default=0.02)
    ap.add_argument("--eos-persistence", type=int, default=3)
    ap.add_argument("--title", default="relu_1L, objective 1e-3",
                    help="overall figure title")
    ap.add_argument("--merge", nargs="*", default=[], metavar="SUMMARY",
                    help="extra summary.json files to fold in, for instance a "
                         "step size re-run for longer; later files win")
    ap.add_argument("--order", type=float, nargs="*", default=None,
                    help="learning rates in the order they should be drawn")
    a = ap.parse_args()

    out = Path(a.out)
    runs = json.load(open(out / "summary.json"))
    by_lr = {r["lr"]: r for r in runs}
    for extra in a.merge:
        for r in json.load(open(extra)):
            by_lr[r["lr"]] = r            # a re-run replaces the earlier one
    if a.order:
        missing = [x for x in a.order if x not in by_lr]
        if missing:
            raise SystemExit(f"no data for learning rates {missing}; "
                             f"available: {sorted(by_lr)}")
        runs = [by_lr[x] for x in a.order]
    else:
        runs = [by_lr[k] for k in sorted(by_lr, reverse=True)]

    for r in runs:
        r["eos_step"] = eos_entry_step(r["steps"], r["sharpness"], r["threshold"],
                                       a.eos_tolerance, a.eos_persistence)

    draw(runs, a.target, out / "all_step_sizes.png", a.title)
    for i, r in enumerate(runs):
        tag = f"{r['lr']:g}".replace(".", "p")
        draw([r], a.target, out / f"eta_{tag}.png", a.title, colours=[i])

    print("\n" + "=" * 94)
    print(f"tolerance {a.eos_tolerance:.0%}, persistence {a.eos_persistence}")
    print(f"{'η':>7} {'2/η':>9} {'steps':>9} {'final loss':>12} {'final acc':>10} "
          f"{'max S':>9} {'maxS/(2/η)':>11}  EoS before target?")
    print("-" * 94)
    for r in runs:
        mx = max(r["sharpness"])
        verdict = (f"YES at {r['eos_step']}" if r["eos_step"] is not None else "no")
        print(f"{r['lr']:>7g} {r['threshold']:>9.3f} {r['final_step']:>9d} "
              f"{r['final_loss']:>12.4e} {100*r['final_accuracy']:>9.2f}% "
              f"{mx:>9.4f} {mx/r['threshold']:>11.3f}  {verdict}")
    print("=" * 94)

    with open(out / "summary.json", "w") as fh:
        json.dump(runs, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
