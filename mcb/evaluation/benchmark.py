"""End-to-end benchmark evaluation orchestrator."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from mcb.decoding.base import Decoder
from mcb.evaluation.metrics import build_instance_report, summarize_benchmark
from mcb.problems.base import BenchmarkSuite, Problem
from mcb.simulation.runner import simulate_system
from mcb.submissions.base import CRNCompiler
from mcb.types import BenchmarkReport, InstanceReport, SimConfig, ValidationConfig
from mcb.validation.checks import validate_system

_DEFAULT_SIM_CONFIG = SimConfig()
_DEFAULT_VALIDATION_CONFIG = ValidationConfig()


def evaluate_submission(
    compiler: CRNCompiler[Any, Any],
    problem: Problem[Any, Any, Any],
    suite: BenchmarkSuite[Any],
    decoder: Decoder[Any, Any],
    sim_config: SimConfig = _DEFAULT_SIM_CONFIG,
    validation_config: ValidationConfig = _DEFAULT_VALIDATION_CONFIG,
    decode_seed: int = 0,
) -> BenchmarkReport:
    """Compile, validate, simulate, decode, and score a submission across a suite."""
    if suite.problem_name != problem.name:
        raise ValueError(
            f"Suite problem_name {suite.problem_name!r} does not match "
            f"problem {problem.name!r}"
        )
    base_sim_key = jax.random.PRNGKey(sim_config.sim_seed)
    n_instances = len(suite.instances)
    decode_rngs = [
        np.random.default_rng(s)
        for s in np.random.SeedSequence(decode_seed).spawn(n_instances)
    ]

    reports: list[InstanceReport] = []
    for idx, instance in enumerate(suite.instances):
        inst_sim_key = jax.random.fold_in(base_sim_key, idx)
        system = compiler.compile(instance)
        x0_arr = validate_system(system, problem, instance, validation_config)
        results, sim_stats = simulate_system(
            system.network,
            x0_arr,
            sim_config,
            requires_trajectory=decoder.requires_trajectory,
            key=inst_sim_key,
        )
        decoded = decoder.decode(
            results,
            system.readout,
            rng=decode_rngs[idx],
            T=sim_config.T,
        )
        eval_batch = problem.evaluate_batch(instance, decoded.assignments)
        reports.append(
            build_instance_report(instance, sim_stats, sim_config, decoded, eval_batch)
        )

    instance_reports = tuple(reports)
    return BenchmarkReport(
        problem_name=problem.name,
        suite_name=suite.name,
        submission_name=compiler.name,
        decoder_name=decoder.name,
        sim_config=sim_config,
        validation_config=validation_config,
        instance_reports=instance_reports,
        summary=summarize_benchmark(instance_reports),
    )


__all__ = [
    "evaluate_submission",
]
