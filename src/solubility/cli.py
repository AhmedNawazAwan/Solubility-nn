"""Command-line interface: ``python -m solubility <command>``.

Commands
--------
prepare-data      validate/clean the ESOL data and write ``results/data_report.json``
verify-backprop   compare hand-derived gradients with autograd and finite differences
overfit-check     show that the MLP can memorise a tiny subset (training-loop sanity check)
run               run experiments: ``--stage core|scaffold|seeds|features|gnn|all``
summarize         aggregate raw results into the summary tables
figures           create all figures (and the error analysis)
report-data       export every number used by the report to ``results/report_data.json``
"""
from __future__ import annotations

import argparse
import json

from .config import load_config, resolve
from .utils import get_logger, write_json


def _cmd_prepare(cfg, args):
    from .data import prepare_dataset

    prepare_dataset(cfg)


def _cmd_backprop(cfg, args):
    from .gradcheck import verify_backprop

    report = {act: verify_backprop(seed=0, activation=act) for act in ("relu", "tanh")}
    write_json(report, resolve(cfg["output_dir"]) / "backprop_check.json")
    for act, r in report.items():
        print(
            f"{act:5s}: max |manual - autograd| = {r['max_abs_diff_manual_vs_autograd']:.2e}, "
            f"max |manual - finite-diff| = {r['max_abs_diff_manual_vs_numeric']:.2e}"
        )


def _cmd_overfit(cfg, args):
    from .experiments import overfit_check

    print(json.dumps(overfit_check(cfg), indent=2))


def _cmd_run(cfg, args):
    from .experiments import run_stage

    models = [m.strip().upper() for m in args.models.split(",")] if args.models else None
    run_stage(cfg, args.stage, models, reverse=args.reverse)


def _cmd_summarize(cfg, args):
    from .analysis import summarize

    summarize(cfg)


def _cmd_figures(cfg, args):
    from .analysis import error_analysis
    from .plots import make_all_figures

    error_analysis(cfg)      # first: it writes the worst-prediction table used by one of the figures
    make_all_figures(cfg)


def _cmd_report_data(cfg, args):
    from .analysis import export_report_data

    export_report_data(cfg)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="solubility", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="optional JSON file overriding configs/default.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare-data").set_defaults(func=_cmd_prepare)
    sub.add_parser("verify-backprop").set_defaults(func=_cmd_backprop)
    sub.add_parser("overfit-check").set_defaults(func=_cmd_overfit)
    run = sub.add_parser("run")
    run.add_argument("--stage", default="core", choices=["core", "scaffold", "seeds", "features", "gnn", "all"])
    run.add_argument("--models", default=None, help="comma-separated subset, e.g. RF,MLP or GNN")
    run.add_argument("--reverse", action="store_true", help="process the plan from the end (to share work between processes)")
    run.set_defaults(func=_cmd_run)
    sub.add_parser("summarize").set_defaults(func=_cmd_summarize)
    sub.add_parser("figures").set_defaults(func=_cmd_figures)
    sub.add_parser("report-data").set_defaults(func=_cmd_report_data)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    get_logger(log_file=resolve(cfg["output_dir"]) / "run.log")
    args.func(cfg, args)


if __name__ == "__main__":
    main()
