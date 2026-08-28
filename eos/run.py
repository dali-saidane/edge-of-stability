"""Command-line entry point.

    python -m eos.run --list-presets
    python -m eos.run --preset phases_sweep
    python -m eos.run --config configs/geometry_relu_1L.yaml
    python -m eos.run --preset alignment_tanh_1L optim.iterations=20000
    python -m eos.run --replot results/phases_sweep

``--preset`` runs one of the experiments of the report (see :mod:`eos.presets`);
``--config`` loads a YAML file. Positional ``key=value`` tokens override any
field, using the same dotted paths as the YAML file. The resolved config is
written next to the results, so a run is always reproducible from its own
output directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ExperimentConfig, apply_overrides
from .history import Sweep
from .plotting import missing_measurements, plot_sweep, save_figure


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eos.run",
        description="Run an Edge-of-Stability experiment.",
        epilog="Example: python -m eos.run --preset phases_sweep optim.iterations=500",
    )
    source = parser.add_argument_group("what to run (choose one)")
    source.add_argument(
        "-p", "--preset", help="name of an experiment; see --list-presets"
    )
    source.add_argument("-c", "--config", type=Path, help="path to a YAML config")
    source.add_argument(
        "--list-presets", action="store_true", help="print the presets and exit"
    )
    source.add_argument(
        "--replot",
        type=Path,
        help="skip training; redraw figures from a saved results directory",
    )

    parser.add_argument(
        "overrides",
        nargs="*",
        default=[],
        help="dotted key=value overrides, e.g. optim.learning_rates=[1.0,0.5]",
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="override output.root for this run"
    )
    parser.add_argument("--no-save", action="store_true", help="do not write results")
    parser.add_argument("--show", action="store_true", help="display figures")
    parser.add_argument(
        "--landscape",
        action="store_true",
        help="also compute the PCA-plane loss/sharpness heat maps "
        "(requires measure.store_iterates)",
    )
    parser.add_argument(
        "--landscape-resolution", type=int, default=40, help="grid points per axis"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        from .presets import describe_presets

        print(describe_presets())
        return 0

    if args.replot:
        return _replot(args)

    cfg = _load_config(args, parser)

    # Catch "figure asks for a series the config never records" before spending
    # hours on the run rather than after.
    for name, flags in missing_measurements(cfg.measure, cfg.output.figures).items():
        print(
            f"warning: panel '{name}' will be empty — "
            f"set {', '.join('measure.' + f for f in flags)} to record it"
        )

    from .trainer import Trainer  # imported late so --help and --list-presets stay fast

    trainer = Trainer(cfg)
    sweep = trainer.run()

    out_dir = cfg.resolved_output_dir
    _draw(cfg, sweep, out_dir, save=not args.no_save)

    # The landscape analysis consumes the stored iterates, so it runs before
    # they are (optionally) discarded to keep history.npz small.
    if args.landscape:
        _draw_landscape(
            cfg, trainer, sweep, out_dir, args.landscape_resolution,
            save=not args.no_save,
        )

    if not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)
        if cfg.output.save_config:
            cfg.to_yaml(out_dir / "config.yaml")
        if cfg.output.save_history:
            if not cfg.output.save_iterates:
                for run in sweep:
                    run.drop_iterates()
            sweep.save(out_dir)

    print(f"\nDone. Results in {out_dir}")
    _summarise(sweep, cfg)
    return 0


def _load_config(args, parser) -> ExperimentConfig:
    if args.preset and args.config:
        parser.error("give either --preset or --config, not both")
    if args.preset:
        from .presets import preset

        cfg = preset(args.preset)
    elif args.config:
        cfg = ExperimentConfig.from_yaml(args.config)
    else:
        parser.error("one of --preset, --config, --replot or --list-presets is required")

    if args.overrides:
        cfg = apply_overrides(cfg, args.overrides)
    if args.output:
        cfg = cfg.override({"output.root": str(args.output)})
    if args.show:
        cfg = cfg.override({"output.show": True})
    return cfg


def _draw(cfg: ExperimentConfig, sweep: Sweep, out_dir: Path, save: bool) -> None:
    import matplotlib.pyplot as plt

    fig = plot_sweep(
        sweep,
        cfg.output.figures,
        title=cfg.name,
        mark_eos=cfg.output.mark_eos,
        eos_tolerance=cfg.output.eos_tolerance,
        eos_persistence=cfg.output.eos_persistence,
        eos_annotate=cfg.output.eos_annotate,
    )
    if save:
        path = save_figure(
            fig, out_dir / f"{cfg.name}.{cfg.output.figure_format}", cfg.output.dpi
        )
        print(f"figure -> {path}")
    if cfg.output.show:
        plt.show()
    else:
        plt.close(fig)


def _draw_landscape(
    cfg: ExperimentConfig, trainer, sweep: Sweep, out_dir: Path, resolution: int, save: bool
) -> None:
    import matplotlib.pyplot as plt

    from .analysis import landscape_from_run
    from .plotting import plot_landscape

    for run in sweep:
        if run.iterates is None:
            print(
                "skipping PCA landscape: no iterates stored "
                "(set measure.store_iterates=true)"
            )
            return
        slice_ = landscape_from_run(
            trainer,
            run,
            resolution=resolution,
            eos_tolerance=cfg.output.eos_tolerance,
            eos_persistence=cfg.output.eos_persistence,
        )
        fig = plot_landscape(
            slice_,
            title=f"{cfg.name} — η = {run.learning_rate:g} "
            f"(PCA plane, {slice_.explained_variance_ratio:.1%} of variance)",
            stability_threshold=run.stability_threshold,
        )
        if save:
            tag = f"{run.learning_rate:g}".replace(".", "p")
            path = save_figure(
                fig,
                out_dir / f"{cfg.name}_landscape_{tag}.{cfg.output.figure_format}",
                cfg.output.dpi,
            )
            print(f"landscape -> {path}")
        if cfg.output.show:
            plt.show()
        else:
            plt.close(fig)


def _replot(args) -> int:
    import matplotlib.pyplot as plt

    directory = args.replot
    sweep = Sweep.load(directory)
    cfg = ExperimentConfig.from_yaml(directory / "config.yaml")
    if args.overrides:
        cfg = apply_overrides(cfg, args.overrides)
    fig = plot_sweep(
        sweep,
        cfg.output.figures,
        title=cfg.name,
        mark_eos=cfg.output.mark_eos,
        eos_tolerance=cfg.output.eos_tolerance,
        eos_persistence=cfg.output.eos_persistence,
        eos_annotate=cfg.output.eos_annotate,
    )
    path = save_figure(
        fig, directory / f"{cfg.name}.{cfg.output.figure_format}", cfg.output.dpi
    )
    print(f"figure -> {path}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)
    return 0


def _summarise(sweep: Sweep, cfg: ExperimentConfig) -> None:
    """One line per run: does the sharpness settle at ``2 / eta``?

    The "EoS at" column is the same number the vertical line on every figure
    marks, computed with the same tolerance and persistence.
    """
    print(f"\n{'η':>8}  {'2/η':>10}  {'final λmax':>12}  {'λmax/(2/η)':>11}  EoS at")
    for run in sweep:
        if "sharpness" not in run:
            continue
        final = run["sharpness"][-1]
        entry = run.eos_entry_step(
            tolerance=cfg.output.eos_tolerance,
            persistence=cfg.output.eos_persistence,
        )
        print(
            f"{run.learning_rate:>8g}  {run.stability_threshold:>10.3f}  "
            f"{final:>12.4f}  {final / run.stability_threshold:>11.3f}  "
            f"{entry if entry is not None else 'never'}"
        )


if __name__ == "__main__":
    sys.exit(main())
