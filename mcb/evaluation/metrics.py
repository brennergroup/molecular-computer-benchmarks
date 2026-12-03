"""Evaluation metrics and reporting helpers for benchmark runs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np

from mcb.problems.base import ProblemInstance
from mcb.types import (
    BatchEvaluation,
    BenchmarkReport,
    DecodedBatch,
    InstanceReport,
    SimConfig,
    SimStats,
    ValidationConfig,
)

_DEFAULT_VALIDATION_CONFIG = ValidationConfig()


def compute_tts99(solve_rate: float, time_per_run: float) -> float | None:
    """Compute 99%-confidence time-to-solution (TTS99).

    Returns ``None`` if ``solve_rate <= 0.0``, ``float(time_per_run)`` if
    ``solve_rate >= 1.0``, and otherwise
    ``time_per_run * ceil(log(0.01) / log(1 - solve_rate))``.
    """
    p = float(solve_rate)
    t = float(time_per_run)
    if not math.isfinite(p):
        raise ValueError(f"solve_rate must be finite, got {solve_rate!r}")
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError(f"time_per_run must be finite and > 0, got {time_per_run!r}")
    if p <= 0.0:
        return None
    if p >= 1.0:
        return t
    n_runs = math.ceil(math.log(0.01) / math.log(1.0 - p))
    return float(t * n_runs)


def build_instance_report(
    instance: ProblemInstance,
    sim_stats: SimStats,
    sim_config: SimConfig,
    decoded: DecodedBatch[Any],
    eval_batch: BatchEvaluation,
) -> InstanceReport:
    """Build an ``InstanceReport`` from simulation statistics and batch evaluation."""
    if not isinstance(instance, ProblemInstance):
        raise TypeError(
            f"Expected a ProblemInstance subclass, got {type(instance).__name__}"
        )
    if not isinstance(decoded, DecodedBatch):
        raise TypeError(
            f"Expected a DecodedBatch instance, got {type(decoded).__name__}"
        )
    if not isinstance(eval_batch, BatchEvaluation):
        raise TypeError(
            f"Expected a BatchEvaluation instance, got {type(eval_batch).__name__}"
        )

    raw_solved = jnp.asarray(eval_batch.is_solved)
    if raw_solved.dtype != jnp.bool_:
        raise TypeError(
            f"BatchEvaluation.is_solved must have bool dtype, got {raw_solved.dtype}"
        )
    raw_score = jnp.asarray(eval_batch.score)
    if not jnp.issubdtype(raw_score.dtype, jnp.number) or jnp.issubdtype(
        raw_score.dtype, jnp.complexfloating
    ):
        raise TypeError(
            f"BatchEvaluation.score must have real numeric dtype, got {raw_score.dtype}"
        )

    is_solved = raw_solved
    score = raw_score.astype(jnp.float32)
    if is_solved.ndim != 1 or score.shape != is_solved.shape:
        raise ValueError(
            "BatchEvaluation.is_solved and score must be 1D arrays with matching shape; "
            f"got {is_solved.shape} and {score.shape}"
        )

    n_assignments = int(is_solved.shape[0])
    if decoded.replicate_ids is not None:
        rep_ids = jnp.asarray(decoded.replicate_ids)
        if not jnp.issubdtype(rep_ids.dtype, jnp.integer):
            raise TypeError(
                f"decoded.replicate_ids must have an integer dtype, got {rep_ids.dtype}"
            )
        if rep_ids.shape != (n_assignments,):
            raise ValueError(
                f"decoded.replicate_ids must have shape {(n_assignments,)}, "
                f"got {rep_ids.shape}"
            )
        if n_assignments > 0 and (
            int(jnp.min(rep_ids)) < 0 or int(jnp.max(rep_ids)) >= sim_stats.n_replicates
        ):
            raise ValueError(
                "decoded.replicate_ids entries must be in "
                f"[0, {sim_stats.n_replicates}), got range "
                f"[{int(jnp.min(rep_ids))}, {int(jnp.max(rep_ids))}]"
            )

    if decoded.valid is None:
        valid = jnp.ones(n_assignments, dtype=jnp.bool_)
    else:
        raw_valid = jnp.asarray(decoded.valid)
        if raw_valid.dtype != jnp.bool_:
            raise TypeError(
                f"decoded.valid must have bool dtype, got {raw_valid.dtype}"
            )
        valid = raw_valid
        if valid.shape != (n_assignments,):
            raise ValueError(
                f"decoded.valid must have shape {(n_assignments,)}, got {valid.shape}"
            )

    if n_assignments == 0:
        valid_rate = 0.0
        solve_rate = 0.0
        mean_score = 0.0
        mean_score_valid: float | None = None
        best_score = 0.0
        n_valid = 0
    else:
        n_valid = int(jnp.sum(valid))
        if n_valid > 0 and not bool(
            jnp.all(jnp.isfinite(jnp.where(valid, score, 0.0)))
        ):
            raise ValueError(
                "BatchEvaluation.score must be finite for all valid entries"
            )
        valid_rate = float(n_valid / n_assignments)
        solve_rate = float(jnp.mean(valid & is_solved))
        masked_score = jnp.where(valid, score, 0.0)
        mean_score = float(jnp.mean(masked_score))
        if n_valid > 0:
            mean_score_valid = float(jnp.sum(masked_score) / n_valid)
            best_score = float(jnp.max(jnp.where(valid, score, -jnp.inf)))
        else:
            mean_score_valid = None
            best_score = 0.0

    effective_time = (
        float(sim_config.T)
        if decoded.replicate_ids is not None
        else float(sim_config.T) * float(sim_stats.n_replicates)
    )
    tts99 = compute_tts99(solve_rate, effective_time)

    extra: dict[str, Any] = {}
    if n_assignments > 0 and eval_batch.extra:
        for key_name, raw_val in eval_batch.extra.items():
            arr = jnp.asarray(raw_val)
            if arr.shape == (n_assignments,) and jnp.issubdtype(arr.dtype, jnp.number):
                if n_valid > 0:
                    extra[f"mean_{key_name}"] = float(
                        jnp.sum(jnp.where(valid, arr.astype(jnp.float32), 0.0))
                        / n_valid
                    )
                else:
                    extra[f"mean_{key_name}"] = None

    return InstanceReport(
        instance_id=instance.instance_id,
        problem_metadata=instance.to_metadata(),
        sim_stats=sim_stats,
        n_assignments=n_assignments,
        valid_rate=valid_rate,
        solve_rate=solve_rate,
        mean_score=mean_score,
        mean_score_valid=mean_score_valid,
        best_score=best_score,
        tts99=tts99,
        decoder_metadata=dict(decoded.metadata),
        extra=extra,
    )


def summarize_benchmark(
    instance_reports: Sequence[InstanceReport],
) -> dict[str, float | int | None]:
    """Aggregate per-instance reports into suite-level summary metrics."""
    n_instances = len(instance_reports)
    if n_instances == 0:
        return {
            "n_instances": 0,
            "mean_solve_rate": None,
            "median_solve_rate": None,
            "instances_solved_rate": None,
            "mean_score": None,
            "mean_best_score": None,
            "mean_valid_rate": None,
            "mean_overflow_rate": None,
            "mean_n_species": None,
            "mean_n_reactions": None,
            "mean_total_initial_molecules": None,
            "total_wall_time_s": 0.0,
        }

    solve_rates = np.array([r.solve_rate for r in instance_reports], dtype=np.float64)
    return {
        "n_instances": int(n_instances),
        "mean_solve_rate": float(np.mean(solve_rates)),
        "median_solve_rate": float(np.median(solve_rates)),
        "instances_solved_rate": float(np.mean(solve_rates > 0.0)),
        "mean_score": float(np.mean([r.mean_score for r in instance_reports])),
        "mean_best_score": float(np.mean([r.best_score for r in instance_reports])),
        "mean_valid_rate": float(np.mean([r.valid_rate for r in instance_reports])),
        "mean_overflow_rate": float(
            np.mean([r.sim_stats.overflow_rate for r in instance_reports])
        ),
        "mean_n_species": float(
            np.mean([r.sim_stats.n_species for r in instance_reports])
        ),
        "mean_n_reactions": float(
            np.mean([r.sim_stats.n_reactions for r in instance_reports])
        ),
        "mean_total_initial_molecules": float(
            np.mean([r.sim_stats.total_initial_molecules for r in instance_reports])
        ),
        "total_wall_time_s": float(
            sum(r.sim_stats.wall_time_s for r in instance_reports)
        ),
    }


def build_benchmark_report(
    instance_reports: Sequence[InstanceReport],
    *,
    problem_name: str,
    suite_name: str,
    submission_name: str,
    decoder_name: str,
    sim_config: SimConfig,
    validation_config: ValidationConfig = _DEFAULT_VALIDATION_CONFIG,
) -> BenchmarkReport:
    """Assemble a ``BenchmarkReport`` from a sequence of ``InstanceReport``s."""
    for field_label, field_val in (
        ("problem_name", problem_name),
        ("suite_name", suite_name),
        ("submission_name", submission_name),
        ("decoder_name", decoder_name),
    ):
        if not isinstance(field_val, str) or not field_val.strip():
            raise ValueError(
                f"{field_label} must be a non-empty string, got {field_val!r}"
            )
    if not isinstance(sim_config, SimConfig):
        raise TypeError(f"Expected a SimConfig, got {type(sim_config).__name__}")
    if not isinstance(validation_config, ValidationConfig):
        raise TypeError(
            f"Expected a ValidationConfig, got {type(validation_config).__name__}"
        )

    reports = tuple(instance_reports)
    for idx, rep in enumerate(reports):
        if not isinstance(rep, InstanceReport):
            raise TypeError(
                f"Expected instance_reports[{idx}] to be InstanceReport, "
                f"got {type(rep).__name__}"
            )

    return BenchmarkReport(
        problem_name=problem_name,
        suite_name=suite_name,
        submission_name=submission_name,
        decoder_name=decoder_name,
        sim_config=sim_config,
        validation_config=validation_config,
        instance_reports=reports,
        summary=summarize_benchmark(reports),
    )


__all__ = [
    "build_benchmark_report",
    "build_instance_report",
    "compute_tts99",
    "summarize_benchmark",
]
