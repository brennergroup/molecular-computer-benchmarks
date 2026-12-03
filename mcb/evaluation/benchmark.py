"""End-to-end benchmark evaluation orchestrator."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from mcb.decoding.base import Decoder, SoftDecoder
from mcb.evaluation.metrics import build_instance_report, summarize_benchmark
from mcb.problems.base import BenchmarkSuite, Problem, ProblemInstance
from mcb.simulation.runner import simulate_system
from mcb.submissions.base import CRNCompiler
from mcb.types import (
    BatchEvaluation,
    BenchmarkReport,
    DecodedBatch,
    InstanceReport,
    SimConfig,
    ValidationConfig,
)
from mcb.validation.checks import validate_system

_DEFAULT_SIM_CONFIG = SimConfig()
_DEFAULT_VALIDATION_CONFIG = ValidationConfig()


def _validate_nonempty_name(obj: Any, role: str) -> str:
    name = getattr(obj, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            f"{role} ({type(obj).__name__}) must define a non-empty string 'name', "
            f"got {name!r}"
        )
    return name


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
    if not isinstance(compiler, CRNCompiler):
        hint = (
            " (wrap callables with mcb.FunctionCompiler(fn))"
            if callable(compiler)
            else ""
        )
        raise TypeError(
            f"Expected a CRNCompiler subclass, got {type(compiler).__name__}{hint}"
        )
    submission_name = _validate_nonempty_name(compiler, "compiler")

    if not isinstance(problem, Problem):
        raise TypeError(f"Expected a Problem subclass, got {type(problem).__name__}")
    problem_name = _validate_nonempty_name(problem, "problem")

    if not isinstance(suite, BenchmarkSuite):
        raise TypeError(f"Expected a BenchmarkSuite, got {type(suite).__name__}")

    if not isinstance(decoder, Decoder):
        if isinstance(decoder, SoftDecoder):
            raise TypeError(
                f"Expected a hard Decoder, got SoftDecoder {type(decoder).__name__}; "
                "compose with a Discretizer via decoder.with_discretizer(...) or "
                "SoftToHardDecoder(...)"
            )
        raise TypeError(f"Expected a Decoder subclass, got {type(decoder).__name__}")
    decoder_name = _validate_nonempty_name(decoder, "decoder")
    if not isinstance(getattr(decoder, "requires_trajectory", None), bool):
        raise TypeError(
            f"decoder.requires_trajectory must be a bool, "
            f"got {type(getattr(decoder, 'requires_trajectory', None)).__name__}"
        )

    if not isinstance(sim_config, SimConfig):
        raise TypeError(f"Expected a SimConfig, got {type(sim_config).__name__}")
    if not isinstance(validation_config, ValidationConfig):
        raise TypeError(
            f"Expected a ValidationConfig, got {type(validation_config).__name__}"
        )
    if isinstance(decode_seed, bool) or not isinstance(decode_seed, (int, np.integer)):
        raise TypeError(
            f"decode_seed must be an integer, got {type(decode_seed).__name__}"
        )

    if suite.problem_name != problem_name:
        raise ValueError(
            f"Suite problem_name {suite.problem_name!r} does not match "
            f"problem {problem_name!r}"
        )
    base_sim_key = jax.random.PRNGKey(sim_config.sim_seed)
    base_decode_key = jax.random.PRNGKey(int(decode_seed))

    reports: list[InstanceReport] = []
    for idx, instance in enumerate(suite.instances):
        if not isinstance(instance, ProblemInstance):
            raise TypeError(
                f"Expected suite.instances[{idx}] to subclass ProblemInstance, "
                f"got {type(instance).__name__}"
            )
        inst_sim_key = jax.random.fold_in(base_sim_key, idx)
        inst_decode_key = jax.random.fold_in(base_decode_key, idx)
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
            key=inst_decode_key,
            T=sim_config.T,
        )
        if not isinstance(decoded, DecodedBatch):
            raise TypeError(
                f"decoder.decode must return a DecodedBatch, got {type(decoded).__name__}"
            )
        eval_batch = problem.evaluate_batch(instance, decoded.assignments)
        if not isinstance(eval_batch, BatchEvaluation):
            raise TypeError(
                "problem.evaluate_batch must return a BatchEvaluation, "
                f"got {type(eval_batch).__name__}"
            )
        reports.append(
            build_instance_report(instance, sim_stats, sim_config, decoded, eval_batch)
        )

    instance_reports = tuple(reports)
    return BenchmarkReport(
        problem_name=problem_name,
        suite_name=suite.name,
        submission_name=submission_name,
        decoder_name=decoder_name,
        sim_config=sim_config,
        validation_config=validation_config,
        instance_reports=instance_reports,
        summary=summarize_benchmark(instance_reports),
    )


__all__ = [
    "evaluate_submission",
]
