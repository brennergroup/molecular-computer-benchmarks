"""Command-line interface for Molecular Computer Benchmarks (mcb)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from mcb.decoding.registry import list_decoders, resolve_decoder
from mcb.evaluation.benchmark import evaluate_submission
from mcb.io.serialization import load_suite, save_report, save_suite
from mcb.problems.base import BenchmarkSuite, Problem
from mcb.problems.graph_coloring import (
    GraphColoringProblem,
    generate_random_graph_coloring_suite,
)
from mcb.problems.maxcut import MaxCutProblem, generate_random_maxcut_suite
from mcb.problems.sat3 import SAT3Problem, generate_random_3sat_suite
from mcb.problems.xorsat3 import XORSAT3Problem, generate_random_3xorsat_suite
from mcb.submissions.base import load_submission
from mcb.types import BenchmarkReport, SimConfig, ValidationConfig
from mcb.validation.checks import ValidationError, validate_system

_PROBLEM_CHOICES = ["3sat", "3xorsat", "maxcut", "graph_coloring"]
_PROBLEM_FACTORIES: dict[str, type[Problem[Any, Any, Any]]] = {
    "3sat": SAT3Problem,
    "3xorsat": XORSAT3Problem,
    "maxcut": MaxCutProblem,
    "graph_coloring": GraphColoringProblem,
}
_DEFAULT_DECODERS: dict[str, str] = {
    "3sat": "final_majority",
    "3xorsat": "final_majority",
    "maxcut": "final_majority",
    "graph_coloring": "final_argmax",
}


def _add_suite_generation_args(
    parser: argparse.ArgumentParser,
    *,
    problem_default: str | None = "3sat",
) -> None:
    problem_help = (
        "Benchmark problem family (default: inferred from --suite-file, else 3sat)."
        if problem_default is None
        else f"Benchmark problem family (default: {problem_default})."
    )
    parser.add_argument(
        "--problem",
        default=problem_default,
        choices=_PROBLEM_CHOICES,
        help=problem_help,
    )
    parser.add_argument(
        "--n-vars",
        type=int,
        default=10,
        help="Number of variables per random instance (default: 10).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Clause-to-variable ratio for 3-SAT (default: 4.26) or 3-XORSAT (default: 0.9).",
    )
    parser.add_argument(
        "--edge-prob",
        type=float,
        default=0.5,
        help="Edge probability for random Max-Cut or Graph Coloring (default: 0.5).",
    )
    parser.add_argument(
        "--n-colors",
        type=int,
        default=3,
        help="Number of colors for Graph Coloring (default: 3).",
    )
    parser.add_argument(
        "--unplanted",
        action="store_true",
        help="Generate unplanted random 3-XORSAT or Graph Coloring instances.",
    )
    parser.add_argument(
        "--weighted",
        action="store_true",
        help="Generate weighted random Max-Cut instances.",
    )
    parser.add_argument(
        "--no-optimal",
        action="store_true",
        help="Skip brute-force optimal cut computation for Max-Cut.",
    )
    parser.add_argument(
        "--n-instances",
        type=int,
        default=10,
        help="Number of random instances to generate (default: 10).",
    )
    parser.add_argument(
        "--suite-seed",
        type=int,
        default=0,
        help="PRNG seed for suite generation (default: 0).",
    )


def _add_problem_and_suite_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--submission",
        required=True,
        help="Submission spec in 'path/to/file.py:symbol' or 'module:symbol' format.",
    )
    parser.add_argument(
        "--suite-file",
        type=Path,
        default=None,
        help="Path to a saved JSON benchmark suite. Overrides random generation flags.",
    )
    _add_suite_generation_args(parser, problem_default=None)


def _add_validation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--disallow-custom-kinetics",
        action="store_true",
        help="Reject reactions whose kinetics are not stochastix.kinetics.MassAction.",
    )
    parser.add_argument(
        "--skip-propensity-check",
        action="store_true",
        help="Skip propensity sanity evaluation at x0 and x=0.",
    )
    parser.add_argument(
        "--require-integer-x0",
        action="store_true",
        help="Require all initial species counts x0 to be integer-valued.",
    )
    parser.add_argument(
        "--max-species",
        type=int,
        default=None,
        help="Optional upper bound on reaction network species count.",
    )
    parser.add_argument(
        "--max-reactions",
        type=int,
        default=None,
        help="Optional upper bound on reaction network reaction count.",
    )
    parser.add_argument(
        "--max-molecules",
        type=float,
        default=None,
        help="Optional upper bound on total initial molecule count sum(x0).",
    )
    parser.add_argument(
        "--max-reaction-order",
        type=int,
        default=None,
        help="Optional upper bound on reaction reactant order.",
    )


def _build_validation_config(args: argparse.Namespace) -> ValidationConfig:
    return ValidationConfig(
        allow_custom_kinetics=not args.disallow_custom_kinetics,
        check_propensity_sanity=not args.skip_propensity_check,
        require_integer_x0=args.require_integer_x0,
        max_species=args.max_species,
        max_reactions=args.max_reactions,
        max_total_molecules=args.max_molecules,
        max_reaction_order=args.max_reaction_order,
    )


def _generate_suite_from_args(
    args: argparse.Namespace,
    *,
    problem_name: str,
    name: str | None = None,
) -> BenchmarkSuite[Any]:
    if problem_name == "3sat":
        alpha = 4.26 if args.alpha is None else args.alpha
        return generate_random_3sat_suite(
            n_vars=args.n_vars,
            alpha=alpha,
            n_instances=args.n_instances,
            seed=args.suite_seed,
            name=name,
        )
    if problem_name == "3xorsat":
        alpha = 0.9 if args.alpha is None else args.alpha
        return generate_random_3xorsat_suite(
            n_vars=args.n_vars,
            alpha=alpha,
            n_instances=args.n_instances,
            seed=args.suite_seed,
            planted=not args.unplanted,
            name=name,
        )
    if problem_name == "maxcut":
        return generate_random_maxcut_suite(
            n_vars=args.n_vars,
            edge_prob=args.edge_prob,
            n_instances=args.n_instances,
            seed=args.suite_seed,
            weighted=args.weighted,
            compute_optimal=not args.no_optimal,
            name=name,
        )
    if problem_name == "graph_coloring":
        return generate_random_graph_coloring_suite(
            n_vars=args.n_vars,
            n_colors=args.n_colors,
            edge_prob=args.edge_prob,
            n_instances=args.n_instances,
            seed=args.suite_seed,
            planted=not args.unplanted,
            name=name,
        )
    raise ValueError(f"Unsupported problem {problem_name!r}")


def _resolve_problem_and_suite(
    args: argparse.Namespace,
) -> tuple[Problem[Any, Any, Any], BenchmarkSuite[Any]]:
    if args.suite_file is not None:
        suite = load_suite(args.suite_file)
        problem_name = suite.problem_name if args.problem is None else args.problem
        factory = _PROBLEM_FACTORIES.get(problem_name)
        if factory is None:
            raise ValueError(f"Unsupported problem {problem_name!r}")
        problem: Problem[Any, Any, Any] = factory()
        if suite.problem_name != problem.name:
            raise ValueError(
                f"Suite problem_name {suite.problem_name!r} does not match "
                f"selected problem {problem.name!r}"
            )
        return problem, suite

    problem_name = "3sat" if args.problem is None else args.problem
    factory = _PROBLEM_FACTORIES.get(problem_name)
    if factory is None:
        raise ValueError(f"Unsupported problem {problem_name!r}")
    return factory(), _generate_suite_from_args(args, problem_name=problem_name)


def _fmt_metric(value: float | None, fmt: str = ".4f") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    return format(value, fmt)


def _print_eval_summary(
    report: BenchmarkReport,
    saved_path: Path | None,
) -> None:
    s = report.summary
    print(f"Submission:          {report.submission_name}")
    print(f"Problem / Suite:     {report.problem_name} / {report.suite_name}")
    print(f"Decoder:             {report.decoder_name}")
    print(f"Instances:           {_fmt_metric(s.get('n_instances'))}")
    print(f"Mean solve rate:     {_fmt_metric(s.get('mean_solve_rate'))}")
    print(f"Median solve rate:   {_fmt_metric(s.get('median_solve_rate'))}")
    print(f"Instances solved:    {_fmt_metric(s.get('instances_solved_rate'))}")
    print(f"Mean score:          {_fmt_metric(s.get('mean_score'))}")
    print(f"Mean best score:     {_fmt_metric(s.get('mean_best_score'))}")
    print(f"Mean valid rate:     {_fmt_metric(s.get('mean_valid_rate'))}")
    print(f"Mean overflow rate:  {_fmt_metric(s.get('mean_overflow_rate'))}")
    print(f"Total wall time (s): {_fmt_metric(s.get('total_wall_time_s'), '.3f')}")
    if saved_path is not None:
        print(f"Saved report:        {saved_path}")


def _cmd_eval(args: argparse.Namespace) -> int:
    problem, suite = _resolve_problem_and_suite(args)
    submission = load_submission(args.submission)
    decoder_spec = (
        args.decoder if args.decoder is not None else _DEFAULT_DECODERS[problem.name]
    )
    decoder = resolve_decoder(
        decoder_spec,
        args.discretizer,
        threshold=args.threshold,
        tie_policy=args.tie_policy,
        n_samples=args.n_decode_samples,
    )
    sim_config = SimConfig(
        T=args.T,
        max_steps=args.max_steps,
        n_replicates=args.n_replicates,
        sim_seed=args.sim_seed,
        save_trajectory=args.save_trajectory,
        save_propensities=args.save_propensities,
        replicate_batch_size=args.replicate_batch_size,
    )
    validation_config = _build_validation_config(args)

    report = evaluate_submission(
        submission=submission,
        problem=problem,
        suite=suite,
        decoder=decoder,
        sim_config=sim_config,
        validation_config=validation_config,
        decode_seed=args.decode_seed,
    )

    saved_path: Path | None = None
    if args.output is not None:
        saved_path = save_report(report, args.output)

    if not args.quiet:
        _print_eval_summary(report, saved_path)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    problem, suite = _resolve_problem_and_suite(args)
    submission = load_submission(args.submission)
    validation_config = _build_validation_config(args)

    rows: list[tuple[str, int, int, float, int]] = []
    for instance in suite.instances:
        system = submission.build(instance)
        x0_arr = validate_system(system, problem, instance, validation_config)
        reactant_orders = np.asarray(system.network.reactant_matrix).sum(axis=0)
        rows.append(
            (
                instance.instance_id,
                system.network.n_species,
                system.network.n_reactions,
                float(jnp.sum(x0_arr)),
                int(np.max(reactant_orders)),
            )
        )

    print(
        f"Validated {len(rows)} instance(s) for submission "
        f"{submission.name!r} on suite {suite.name!r}:"
    )
    header = (
        f"{'instance_id':<16} {'n_species':>10} {'n_reactions':>12} "
        f"{'total_x0':>12} {'max_order':>10}"
    )
    print(header)
    print("-" * len(header))
    for inst_id, n_sp, n_rxn, total_x0, max_order in rows:
        print(
            f"{inst_id:<16} {n_sp:>10d} {n_rxn:>12d} {total_x0:>12.2f} {max_order:>10d}"
        )
    return 0


def _cmd_list_decoders(_args: argparse.Namespace) -> int:
    infos = list_decoders()
    name_w = max([len("name"), *(len(info.name) for info in infos)])
    kind_w = max([len("kind"), *(len(info.kind) for info in infos)])
    traj_w = len("requires_trajectory")
    header = (
        f"{'name':<{name_w}}  {'kind':<{kind_w}}  "
        f"{'requires_trajectory':<{traj_w}}  description"
    )
    print(header)
    print("-" * len(header))
    for info in infos:
        print(
            f"{info.name:<{name_w}}  {info.kind:<{kind_w}}  "
            f"{info.requires_trajectory!s:<{traj_w}}  {info.description}"
        )
    return 0


def _cmd_generate_suite(args: argparse.Namespace) -> int:
    suite = _generate_suite_from_args(args, problem_name=args.problem, name=args.name)
    out_path = save_suite(suite, args.output)
    print(
        f"Generated suite {suite.name!r} ({len(suite.instances)} instances) "
        f"-> {out_path}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``mcb`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="mcb",
        description="Molecular Computer Benchmarks (mcb) CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # mcb eval
    eval_parser = subparsers.add_parser(
        "eval",
        help="Build, validate, simulate, decode, and evaluate a CRN submission.",
    )
    _add_problem_and_suite_args(eval_parser)
    eval_parser.add_argument(
        "--n-replicates",
        type=int,
        default=64,
        help="Number of stochastic simulation replicates per instance (default: 64).",
    )
    eval_parser.add_argument(
        "--T",
        type=float,
        default=100.0,
        help="Simulation time horizon (default: 100.0).",
    )
    eval_parser.add_argument(
        "--max-steps",
        type=int,
        default=100_000,
        help="Maximum DirectMethod reaction steps per replicate (default: 100000).",
    )
    eval_parser.add_argument(
        "--sim-seed",
        type=int,
        default=0,
        help="Base JAX PRNG seed for simulations (default: 0).",
    )
    eval_parser.add_argument(
        "--save-trajectory",
        action="store_true",
        help="Always save full simulation trajectories even for final-state decoders.",
    )
    eval_parser.add_argument(
        "--save-propensities",
        action="store_true",
        help="Save reaction propensities in simulation results.",
    )
    eval_parser.add_argument(
        "--replicate-batch-size",
        type=int,
        default=None,
        help="Optional chunk size for batched vmap simulation replicates.",
    )
    eval_parser.add_argument(
        "--decoder",
        default=None,
        help=(
            "Built-in decoder name or 'path/to/file.py:symbol' "
            "(default: final_argmax for graph_coloring, final_majority otherwise)."
        ),
    )
    eval_parser.add_argument(
        "--discretizer",
        choices=["threshold", "sample", "argmax", "categorical"],
        default=None,
        help="Discretizer to compose with a soft decoder (default: None).",
    )
    eval_parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold used by ThresholdDiscretizer (default: 0.5).",
    )
    eval_parser.add_argument(
        "--tie-policy",
        choices=["false", "true", "first", "random", "invalid"],
        default=None,
        help=(
            "Tie-breaking policy for hard decoders/thresholding "
            "(default: decoder-specific)."
        ),
    )
    eval_parser.add_argument(
        "--n-decode-samples",
        type=int,
        default=1,
        help="Samples per replicate for stochastic discretizers (default: 1).",
    )
    eval_parser.add_argument(
        "--decode-seed",
        type=int,
        default=0,
        help="Base JAX PRNG seed for decoding (default: 0).",
    )
    _add_validation_args(eval_parser)
    eval_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for saving the JSON BenchmarkReport.",
    )
    eval_parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress summary output to stdout.",
    )
    eval_parser.set_defaults(handler=_cmd_eval)

    # mcb validate
    validate_parser = subparsers.add_parser(
        "validate",
        help="Build and validate a submission across a suite without simulating.",
    )
    _add_problem_and_suite_args(validate_parser)
    _add_validation_args(validate_parser)
    validate_parser.set_defaults(handler=_cmd_validate)

    # mcb list-decoders
    list_parser = subparsers.add_parser(
        "list-decoders",
        help="List built-in decoders and their trajectory requirements.",
    )
    list_parser.set_defaults(handler=_cmd_list_decoders)

    # mcb generate-suite
    gen_parser = subparsers.add_parser(
        "generate-suite",
        help="Generate and save a deterministic random benchmark suite JSON.",
    )
    _add_suite_generation_args(gen_parser)
    gen_parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional custom suite name.",
    )
    gen_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON file path for the generated suite.",
    )
    gen_parser.set_defaults(handler=_cmd_generate_suite)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``mcb`` CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.handler(args))
    except (
        ValidationError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        FileNotFoundError,
        ImportError,
        AttributeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "build_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
