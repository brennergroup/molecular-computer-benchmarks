"""Command-line interface for Molecular Computer Benchmarks (mcb)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from mcb.decoding.base import SoftToHardDecoder
from mcb.decoding.binary import (
    FinalMajorityDecoder,
    FinalRatioSoftDecoder,
    TailMeanRatioSoftDecoder,
)
from mcb.decoding.categorical import (
    FinalArgmaxDecoder,
    FinalCategoricalRatioSoftDecoder,
    TailMeanCategoricalRatioSoftDecoder,
)
from mcb.decoding.registry import list_decoders, resolve_decoder
from mcb.evaluation.benchmark import evaluate_submission
from mcb.io.serialization import load_suite, save_report, save_suite
from mcb.problems.base import (
    BenchmarkSuite,
    BinaryPairReadout,
    CategoricalReadout,
    Problem,
)
from mcb.problems.graph_coloring import (
    GraphColoringProblem,
    generate_random_graph_coloring_suite,
)
from mcb.problems.hamiltonian_path import (
    DEFAULT_HAMILTONIAN_PATH_EDGE_PROB,
    DEFAULT_HAMILTONIAN_PATH_N_VARS,
    HamiltonianPathProblem,
    generate_random_hamiltonian_path_suite,
)
from mcb.problems.maxcut import MaxCutProblem, generate_random_maxcut_suite
from mcb.problems.sat3 import SAT3Problem, generate_random_3sat_suite
from mcb.problems.subgraph_iso import (
    DEFAULT_SUBGRAPH_ISO_PATTERN_EDGE_PROB,
    DEFAULT_SUBGRAPH_ISO_TARGET_EDGE_PROB,
    SubgraphIsoProblem,
    generate_random_subgraph_iso_suite,
)
from mcb.problems.xorsat3 import XORSAT3Problem, generate_random_3xorsat_suite
from mcb.submissions.base import load_submission
from mcb.types import BenchmarkReport, SimConfig, ValidationConfig
from mcb.validation.checks import ValidationError, validate_system


@dataclass(frozen=True)
class _ProblemCLISpec:
    name: str
    help: str
    problem_cls: type[Problem[Any, Any, Any]]
    default_decoder: str
    add_gen_args: Callable[[argparse.ArgumentParser], None]
    generate_suite: Callable[[argparse.Namespace, str | None], BenchmarkSuite[Any]]


def _add_suite_gen_args(parser: argparse.ArgumentParser) -> None:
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


def _add_common_gen_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--n-vars",
        type=int,
        default=10,
        help="Number of variables per random instance (default: 10).",
    )
    _add_suite_gen_args(parser)


def _add_3sat_args(parser: argparse.ArgumentParser) -> None:
    _add_common_gen_args(parser)
    parser.add_argument(
        "--alpha",
        type=float,
        default=4.26,
        help="Clause-to-variable ratio (default: 4.26).",
    )
    parser.add_argument(
        "--planted",
        action="store_true",
        help="Generate planted (guaranteed-satisfiable) random 3-SAT instances.",
    )


def _add_3xorsat_args(parser: argparse.ArgumentParser) -> None:
    _add_common_gen_args(parser)
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.75,
        help="Clause-to-variable ratio (default: 0.75).",
    )
    parser.add_argument(
        "--planted",
        action="store_true",
        help="Generate planted (guaranteed-satisfiable) random 3-XORSAT instances.",
    )


def _add_maxcut_args(parser: argparse.ArgumentParser) -> None:
    _add_common_gen_args(parser)
    parser.add_argument(
        "--edge-prob",
        type=float,
        default=0.5,
        help="Edge probability for Erdős-Rényi graphs (default: 0.5).",
    )
    parser.add_argument(
        "--weighted",
        action="store_true",
        help="Generate positive weighted random Max-Cut instances.",
    )
    parser.add_argument(
        "--no-optimal",
        action="store_true",
        help="Skip brute-force optimal cut computation.",
    )


def _add_graph_coloring_args(parser: argparse.ArgumentParser) -> None:
    _add_common_gen_args(parser)
    parser.add_argument(
        "--n-colors",
        type=int,
        default=3,
        help="Number of colors k (default: 3).",
    )
    density_group = parser.add_mutually_exclusive_group()
    density_group.add_argument(
        "--avg-degree",
        type=float,
        default=None,
        help="Target average vertex degree for random graphs (default: 3.5 when --edge-prob is not set).",
    )
    density_group.add_argument(
        "--edge-prob",
        type=float,
        default=None,
        help="Optional explicit Erdős-Rényi edge probability overriding --avg-degree.",
    )
    parser.add_argument(
        "--planted",
        action="store_true",
        help="Generate planted (guaranteed k-colorable) random Graph Coloring instances.",
    )


def _add_subgraph_iso_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--n-pattern",
        type=int,
        default=4,
        help="Number of vertices in pattern graph H (default: 4).",
    )
    parser.add_argument(
        "--n-target",
        type=int,
        default=8,
        help="Number of vertices in target graph G (default: 8).",
    )
    _add_suite_gen_args(parser)
    parser.add_argument(
        "--pattern-edge-prob",
        type=float,
        default=DEFAULT_SUBGRAPH_ISO_PATTERN_EDGE_PROB,
        help=(
            "Edge probability for Erdős-Rényi pattern graph H "
            f"(default: {DEFAULT_SUBGRAPH_ISO_PATTERN_EDGE_PROB})."
        ),
    )
    parser.add_argument(
        "--target-edge-prob",
        type=float,
        default=DEFAULT_SUBGRAPH_ISO_TARGET_EDGE_PROB,
        help=(
            "Edge probability for Erdős-Rényi target graph G "
            f"(default: {DEFAULT_SUBGRAPH_ISO_TARGET_EDGE_PROB})."
        ),
    )
    parser.add_argument(
        "--induced",
        action="store_true",
        help="Require induced subgraph isomorphism (preserve both edges and non-edges).",
    )
    parser.add_argument(
        "--planted",
        action="store_true",
        help="Generate planted (guaranteed-isomorphic) random Subgraph Isomorphism instances.",
    )


def _add_hamiltonian_path_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--n-vars",
        type=int,
        default=DEFAULT_HAMILTONIAN_PATH_N_VARS,
        help=(
            "Number of vertices per random instance "
            f"(default: {DEFAULT_HAMILTONIAN_PATH_N_VARS})."
        ),
    )
    _add_suite_gen_args(parser)
    parser.add_argument(
        "--edge-prob",
        type=float,
        default=DEFAULT_HAMILTONIAN_PATH_EDGE_PROB,
        help=(
            "Edge probability for random Erdős-Rényi graphs "
            f"(default: {DEFAULT_HAMILTONIAN_PATH_EDGE_PROB})."
        ),
    )
    parser.add_argument(
        "--directed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use directed graphs (default: True, Adleman setting; pass --no-directed for undirected).",
    )
    parser.add_argument(
        "--cycle",
        action="store_true",
        help="Require a Hamiltonian cycle instead of a path.",
    )
    parser.add_argument(
        "--pin-endpoints",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Pin start and end vertices "
            "(default: True for paths, False for --cycle; pass --no-pin-endpoints for free paths)."
        ),
    )
    parser.add_argument(
        "--planted",
        action="store_true",
        help="Generate planted (guaranteed-Hamiltonian) random instances.",
    )


def _gen_3sat(args: argparse.Namespace, name: str | None) -> BenchmarkSuite[Any]:
    return generate_random_3sat_suite(
        n_vars=args.n_vars,
        alpha=args.alpha,
        n_instances=args.n_instances,
        seed=args.suite_seed,
        planted=args.planted,
        name=name,
    )


def _gen_3xorsat(args: argparse.Namespace, name: str | None) -> BenchmarkSuite[Any]:
    return generate_random_3xorsat_suite(
        n_vars=args.n_vars,
        alpha=args.alpha,
        n_instances=args.n_instances,
        seed=args.suite_seed,
        planted=args.planted,
        name=name,
    )


def _gen_maxcut(args: argparse.Namespace, name: str | None) -> BenchmarkSuite[Any]:
    return generate_random_maxcut_suite(
        n_vars=args.n_vars,
        edge_prob=args.edge_prob,
        n_instances=args.n_instances,
        seed=args.suite_seed,
        weighted=args.weighted,
        compute_optimal=not args.no_optimal,
        name=name,
    )


def _gen_graph_coloring(
    args: argparse.Namespace, name: str | None
) -> BenchmarkSuite[Any]:
    return generate_random_graph_coloring_suite(
        n_vars=args.n_vars,
        n_colors=args.n_colors,
        avg_degree=args.avg_degree,
        n_instances=args.n_instances,
        seed=args.suite_seed,
        edge_prob=args.edge_prob,
        planted=args.planted,
        name=name,
    )


def _gen_subgraph_iso(
    args: argparse.Namespace, name: str | None
) -> BenchmarkSuite[Any]:
    return generate_random_subgraph_iso_suite(
        n_pattern=args.n_pattern,
        n_target=args.n_target,
        pattern_edge_prob=args.pattern_edge_prob,
        target_edge_prob=args.target_edge_prob,
        n_instances=args.n_instances,
        seed=args.suite_seed,
        induced=args.induced,
        planted=args.planted,
        name=name,
    )


def _gen_hamiltonian_path(
    args: argparse.Namespace, name: str | None
) -> BenchmarkSuite[Any]:
    return generate_random_hamiltonian_path_suite(
        n_vars=args.n_vars,
        edge_prob=args.edge_prob,
        n_instances=args.n_instances,
        seed=args.suite_seed,
        directed=args.directed,
        cycle=args.cycle,
        pin_endpoints=args.pin_endpoints,
        planted=args.planted,
        name=name,
    )


_PROBLEM_SPECS: dict[str, _ProblemCLISpec] = {
    "3sat": _ProblemCLISpec(
        name="3sat",
        help="Uniform random 3-SAT.",
        problem_cls=SAT3Problem,
        default_decoder="final_majority",
        add_gen_args=_add_3sat_args,
        generate_suite=_gen_3sat,
    ),
    "3xorsat": _ProblemCLISpec(
        name="3xorsat",
        help="Random 3-XORSAT parity equations.",
        problem_cls=XORSAT3Problem,
        default_decoder="final_majority",
        add_gen_args=_add_3xorsat_args,
        generate_suite=_gen_3xorsat,
    ),
    "maxcut": _ProblemCLISpec(
        name="maxcut",
        help="Weighted or unweighted Graph Max-Cut.",
        problem_cls=MaxCutProblem,
        default_decoder="final_majority",
        add_gen_args=_add_maxcut_args,
        generate_suite=_gen_maxcut,
    ),
    "graph_coloring": _ProblemCLISpec(
        name="graph_coloring",
        help="Graph k-Coloring.",
        problem_cls=GraphColoringProblem,
        default_decoder="final_argmax",
        add_gen_args=_add_graph_coloring_args,
        generate_suite=_gen_graph_coloring,
    ),
    "subgraph_iso": _ProblemCLISpec(
        name="subgraph_iso",
        help="Undirected Subgraph Isomorphism (non-induced or induced).",
        problem_cls=SubgraphIsoProblem,
        default_decoder="final_argmax",
        add_gen_args=_add_subgraph_iso_args,
        generate_suite=_gen_subgraph_iso,
    ),
    "hamiltonian_path": _ProblemCLISpec(
        name="hamiltonian_path",
        help="Hamiltonian Path / Cycle (defaults to Adleman's directed pinned-endpoint path).",
        problem_cls=HamiltonianPathProblem,
        default_decoder="final_argmax",
        add_gen_args=_add_hamiltonian_path_args,
        generate_suite=_gen_hamiltonian_path,
    ),
}


def _add_submission_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--submission",
        required=True,
        help="Submission spec in 'path/to/file.py:symbol' or 'module:symbol' format.",
    )


def _add_suite_file_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--suite-file",
        type=Path,
        required=True,
        help="Path to a saved JSON benchmark suite.",
    )
    parser.add_argument(
        "--problem",
        choices=list(_PROBLEM_SPECS),
        default=None,
        help="Optional expected problem family to verify against the suite file.",
    )


def _add_eval_args(
    parser: argparse.ArgumentParser,
    *,
    default_decoder_label: str,
) -> None:
    sim_group = parser.add_argument_group("Simulation")
    sim_group.add_argument(
        "--n-replicates",
        type=int,
        default=64,
        help="Number of stochastic simulation replicates per instance (default: 64).",
    )
    sim_group.add_argument(
        "--T",
        type=float,
        default=100.0,
        help="Simulation time horizon (default: 100.0).",
    )
    sim_group.add_argument(
        "--max-steps",
        type=int,
        default=100_000,
        help="Maximum DirectMethod reaction steps per replicate (default: 100000).",
    )
    sim_group.add_argument(
        "--sim-seed",
        type=int,
        default=0,
        help="Base JAX PRNG seed for simulations (default: 0).",
    )
    sim_group.add_argument(
        "--save-trajectory",
        action="store_true",
        help="Always save full simulation trajectories even for final-state decoders.",
    )
    sim_group.add_argument(
        "--save-propensities",
        action="store_true",
        help="Save reaction propensities in simulation results.",
    )
    sim_group.add_argument(
        "--replicate-batch-size",
        type=int,
        default=None,
        help="Optional chunk size for batched vmap simulation replicates.",
    )

    dec_group = parser.add_argument_group("Decoding")
    dec_group.add_argument(
        "--decoder",
        default=None,
        help=(
            "Built-in decoder name or 'path/to/file.py:symbol' "
            f"(default: {default_decoder_label})."
        ),
    )
    dec_group.add_argument(
        "--discretizer",
        choices=["threshold", "sample", "argmax", "categorical"],
        default=None,
        help="Discretizer to compose with a soft decoder (default: None).",
    )
    dec_group.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold used by ThresholdDiscretizer (default: 0.5).",
    )
    dec_group.add_argument(
        "--tie-policy",
        choices=["false", "true", "first", "random", "invalid"],
        default=None,
        help=(
            "Tie-breaking policy for hard decoders/thresholding "
            "(default: decoder-specific)."
        ),
    )
    dec_group.add_argument(
        "--n-decode-samples",
        type=int,
        default=1,
        help="Samples per replicate for stochastic discretizers (default: 1).",
    )
    dec_group.add_argument(
        "--decode-seed",
        type=int,
        default=0,
        help="Base JAX PRNG seed for decoding (default: 0).",
    )

    val_group = parser.add_argument_group("Validation")
    val_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and validate systems, decoder, and configs without simulating.",
    )
    val_group.add_argument(
        "--disallow-custom-kinetics",
        action="store_true",
        help="Reject reactions whose kinetics are not stochastix.kinetics.MassAction.",
    )
    val_group.add_argument(
        "--skip-propensity-check",
        action="store_true",
        help="Skip propensity sanity evaluation at x0 and x=0.",
    )
    val_group.add_argument(
        "--require-integer-x0",
        action="store_true",
        help="Require all initial species counts x0 to be integer-valued.",
    )
    val_group.add_argument(
        "--max-species",
        type=int,
        default=None,
        help="Optional upper bound on reaction network species count.",
    )
    val_group.add_argument(
        "--max-reactions",
        type=int,
        default=None,
        help="Optional upper bound on reaction network reaction count.",
    )
    val_group.add_argument(
        "--max-molecules",
        type=float,
        default=None,
        help="Optional upper bound on total initial molecule count sum(x0).",
    )
    val_group.add_argument(
        "--max-reaction-order",
        type=int,
        default=None,
        help="Optional upper bound on reaction reactant order.",
    )

    out_group = parser.add_argument_group("Output")
    out_group.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for saving the JSON BenchmarkReport.",
    )
    out_group.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress summary output to stdout.",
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


def _resolve_problem_and_suite(
    args: argparse.Namespace,
) -> tuple[Problem[Any, Any, Any], BenchmarkSuite[Any], _ProblemCLISpec]:
    spec: _ProblemCLISpec | None = args.problem_spec
    if spec is None:
        suite = load_suite(args.suite_file)
        problem_name = suite.problem_name if args.problem is None else args.problem
        resolved_spec = _PROBLEM_SPECS.get(problem_name)
        if resolved_spec is None:
            raise ValueError(f"Unsupported problem {problem_name!r}")
        problem: Problem[Any, Any, Any] = resolved_spec.problem_cls()
        if suite.problem_name != problem.name:
            raise ValueError(
                f"Suite problem_name {suite.problem_name!r} does not match "
                f"selected problem {problem.name!r}"
            )
        return problem, suite, resolved_spec

    return spec.problem_cls(), spec.generate_suite(args, None), spec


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


def _validate_decoder_readout_compatibility(decoder: Any, readout: Any) -> None:
    base = decoder.soft_decoder if isinstance(decoder, SoftToHardDecoder) else decoder
    if isinstance(
        base, (FinalMajorityDecoder, FinalRatioSoftDecoder, TailMeanRatioSoftDecoder)
    ) and not isinstance(readout, BinaryPairReadout):
        raise ValidationError(
            f"Decoder {decoder.name!r} requires a BinaryPairReadout, "
            f"got {type(readout).__name__}"
        )
    if isinstance(
        base,
        (
            FinalArgmaxDecoder,
            FinalCategoricalRatioSoftDecoder,
            TailMeanCategoricalRatioSoftDecoder,
        ),
    ) and not isinstance(readout, CategoricalReadout):
        raise ValidationError(
            f"Decoder {decoder.name!r} requires a CategoricalReadout, "
            f"got {type(readout).__name__}"
        )


def _run_dry_run(
    submission: Any,
    problem: Problem[Any, Any, Any],
    suite: BenchmarkSuite[Any],
    decoder: Any,
    validation_config: ValidationConfig,
    *,
    quiet: bool,
) -> int:
    if not isinstance(suite.name, str) or not suite.name.strip():
        raise ValueError(f"suite.name must be a non-empty string, got {suite.name!r}")

    rows: list[tuple[str, int, int, float, int]] = []
    for instance in suite.instances:
        system = submission.build(instance)
        x0_arr = validate_system(system, problem, instance, validation_config)
        _validate_decoder_readout_compatibility(decoder, system.readout)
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

    if not quiet:
        print(
            f"Validated {len(rows)} instance(s) for submission "
            f"{submission.name!r} on {problem.name!r} suite {suite.name!r} "
            f"(decoder={decoder.name!r}):"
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


def _cmd_eval(args: argparse.Namespace) -> int:
    problem, suite, spec = _resolve_problem_and_suite(args)
    submission = load_submission(args.submission)
    decoder_spec = args.decoder if args.decoder is not None else spec.default_decoder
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

    if args.dry_run:
        return _run_dry_run(
            submission,
            problem,
            suite,
            decoder,
            validation_config,
            quiet=args.quiet,
        )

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
    spec: _ProblemCLISpec = args.problem_spec
    suite = spec.generate_suite(args, args.name)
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

    # mcb eval <target>
    eval_parser = subparsers.add_parser(
        "eval",
        help="Build, validate, simulate, decode, and evaluate a CRN submission.",
    )
    eval_targets = eval_parser.add_subparsers(dest="target", required=True)
    eval_suite_parser = eval_targets.add_parser(
        "suite",
        help="Evaluate a submission on a saved JSON benchmark suite.",
    )
    _add_submission_arg(eval_suite_parser)
    _add_suite_file_args(eval_suite_parser)
    _add_eval_args(
        eval_suite_parser, default_decoder_label="inferred from suite problem"
    )
    eval_suite_parser.set_defaults(handler=_cmd_eval, problem_spec=None)

    for spec in _PROBLEM_SPECS.values():
        sub = eval_targets.add_parser(spec.name, help=spec.help)
        _add_submission_arg(sub)
        spec.add_gen_args(sub)
        _add_eval_args(sub, default_decoder_label=spec.default_decoder)
        sub.set_defaults(handler=_cmd_eval, problem_spec=spec)

    # mcb list-decoders
    list_parser = subparsers.add_parser(
        "list-decoders",
        help="List built-in decoders and their trajectory requirements.",
    )
    list_parser.set_defaults(handler=_cmd_list_decoders)

    # mcb generate-suite <problem>
    gen_parser = subparsers.add_parser(
        "generate-suite",
        help="Generate and save a deterministic random benchmark suite JSON.",
    )
    gen_targets = gen_parser.add_subparsers(dest="problem", required=True)
    for spec in _PROBLEM_SPECS.values():
        sub = gen_targets.add_parser(spec.name, help=spec.help)
        spec.add_gen_args(sub)
        sub.add_argument(
            "--name",
            type=str,
            default=None,
            help="Optional custom suite name.",
        )
        sub.add_argument(
            "--output",
            type=Path,
            required=True,
            help="Output JSON file path for the generated suite.",
        )
        sub.set_defaults(handler=_cmd_generate_suite, problem_spec=spec)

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
