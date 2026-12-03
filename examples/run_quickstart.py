"""Quickstart script comparing baseline 3-SAT CRN compilers and decoders."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    from examples.chemical_walksat import ChemicalWalkSATCompiler
    from examples.custom_decoder import EnsembleMeanSoftDecoder, TailMajorityHardDecoder
    from examples.custom_kinetics_sat import HillWalkSATCompiler
    from examples.random_walk_sat import RandomWalkSATCompiler
except ModuleNotFoundError:
    from chemical_walksat import ChemicalWalkSATCompiler
    from custom_decoder import EnsembleMeanSoftDecoder, TailMajorityHardDecoder
    from custom_kinetics_sat import HillWalkSATCompiler
    from random_walk_sat import RandomWalkSATCompiler
from mcb import (
    SAT3Problem,
    SimConfig,
    SoftToHardDecoder,
    ThresholdDiscretizer,
    evaluate_submission,
    generate_random_3sat_suite,
    resolve_decoder,
    save_report,
)


def _fmt(val: float | None, fmt: str = ".3f") -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int):
        return str(val)
    return format(val, fmt)


def main(argv: list[str] | None = None) -> int:
    """Run a small comparison across compilers and decoders and print summary metrics."""
    parser = argparse.ArgumentParser(description="mcb quickstart comparison")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional directory to write JSON reports into.",
    )
    args = parser.parse_args(argv)

    suite = generate_random_3sat_suite(
        n_vars=5,
        alpha=3.0,
        n_instances=5,
        seed=0,
        name="quickstart_3sat_n5_a3.0",
    )
    problem = SAT3Problem()
    sim_config = SimConfig(T=30.0, max_steps=500, n_replicates=16, sim_seed=0)

    runs: list[tuple[Any, Any]] = [
        (RandomWalkSATCompiler(), resolve_decoder("final_majority")),
        (ChemicalWalkSATCompiler(), resolve_decoder("final_majority")),
        (
            ChemicalWalkSATCompiler(),
            resolve_decoder("final_ratio", discretizer="threshold"),
        ),
        (
            HillWalkSATCompiler(),
            resolve_decoder("tail_mean_ratio", discretizer="sample", n_samples=2),
        ),
        (
            HillWalkSATCompiler(),
            SoftToHardDecoder(EnsembleMeanSoftDecoder(), ThresholdDiscretizer()),
        ),
        (HillWalkSATCompiler(), TailMajorityHardDecoder()),
    ]

    header = (
        f"{'submission':<18} {'decoder':<24} {'solve_rate':>10} "
        f"{'best_score':>10} {'mean_score':>10} {'wall_s':>8}"
    )
    print(f"Suite: {suite.name} ({len(suite.instances)} instances)")
    print(header)
    print("-" * len(header))

    for submission, decoder in runs:
        report = evaluate_submission(
            submission=submission,
            problem=problem,
            suite=suite,
            decoder=decoder,
            sim_config=sim_config,
            decode_seed=0,
        )
        s = report.summary
        print(
            f"{report.submission_name:<18} {report.decoder_name:<24} "
            f"{_fmt(s['mean_solve_rate']):>10} "
            f"{_fmt(s['mean_best_score']):>10} "
            f"{_fmt(s['mean_score']):>10} "
            f"{_fmt(s['total_wall_time_s'], '.2f'):>8}"
        )
        if args.output is not None:
            safe_dec = report.decoder_name.replace("+", "_")
            save_report(
                report,
                args.output / f"{report.submission_name}__{safe_dec}.json",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
