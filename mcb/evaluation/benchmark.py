"""End-to-end and decoupled benchmark evaluation helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, overload

import jax
import jax.numpy as jnp
import numpy as np
import stochastix as stx

from mcb.decoding.base import Decoder, SoftDecoder
from mcb.evaluation.metrics import build_benchmark_report, build_instance_report
from mcb.problems.base import BenchmarkSuite, Problem, ProblemInstance, ReadoutSpec
from mcb.simulation.runner import simulate_system
from mcb.submissions.base import Submission
from mcb.types import (
    BatchEvaluation,
    BenchmarkReport,
    DecodedBatch,
    InstanceReport,
    SimConfig,
    SimStats,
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


def _validate_hard_decoder(decoder: Any, role: str = "decoder") -> str:
    if not isinstance(decoder, Decoder):
        if isinstance(decoder, SoftDecoder):
            raise TypeError(
                f"Expected a hard Decoder for {role}, got SoftDecoder "
                f"{type(decoder).__name__}; compose with a Discretizer via "
                "decoder.with_discretizer(...) or SoftToHardDecoder(...)"
            )
        raise TypeError(
            f"Expected a Decoder subclass for {role}, got {type(decoder).__name__}"
        )
    decoder_name = _validate_nonempty_name(decoder, role)
    if not isinstance(getattr(decoder, "requires_trajectory", None), bool):
        raise TypeError(
            f"{role}.requires_trajectory must be a bool, "
            f"got {type(getattr(decoder, 'requires_trajectory', None)).__name__}"
        )
    return decoder_name


def _fallback_sim_stats(results: stx.SimulationResults) -> SimStats:
    """Infer basic SimStats from raw stochastix SimulationResults when omitted."""
    x_arr = jnp.asarray(results.x)
    if x_arr.ndim < 2 or x_arr.shape[-2] < 1:
        raise ValueError(
            "results.x must have shape (..., n_timepoints, n_species) with "
            f"n_timepoints >= 1, got shape {x_arr.shape}"
        )
    t_arr = jnp.asarray(results.t)
    if t_arr.ndim < 1 or t_arr.shape[-1] < 1:
        raise ValueError(
            "results.t must have shape (..., n_timepoints) with "
            f"n_timepoints >= 1, got shape {t_arr.shape}"
        )
    n_replicates = int(x_arr.shape[0]) if x_arr.ndim >= 3 else 1
    n_species = int(x_arr.shape[-1])
    total_initial_molecules = float(jnp.mean(jnp.sum(x_arr[..., 0, :], axis=-1)))
    n_reactions = (
        int(jnp.asarray(results.propensities).shape[-1])
        if results.propensities is not None
        else (
            int(jnp.asarray(results.reaction_weights).shape[-1])
            if results.reaction_weights is not None
            else 0
        )
    )
    overflow_rate = (
        float(jnp.mean(jnp.asarray(results.time_overflow)))
        if results.time_overflow is not None
        else 0.0
    )
    mean_final_time = float(jnp.mean(t_arr[..., -1]))
    mean_steps = (
        float(jnp.mean(jnp.sum(jnp.asarray(results.reactions) >= 0, axis=-1)))
        if results.reactions is not None
        else None
    )
    return SimStats(
        n_species=n_species,
        n_reactions=n_reactions,
        total_initial_molecules=total_initial_molecules,
        n_replicates=n_replicates,
        overflow_rate=overflow_rate,
        mean_final_time=mean_final_time,
        mean_steps=mean_steps,
        wall_time_s=0.0,
    )


def _resolve_decoder_map(
    decoder: Decoder[Any, Any]
    | Sequence[Decoder[Any, Any]]
    | Mapping[str, Decoder[Any, Any]],
) -> tuple[bool, dict[str, Decoder[Any, Any]]]:
    if isinstance(decoder, Decoder):
        dec_name = _validate_hard_decoder(decoder)
        return False, {dec_name: decoder}

    if isinstance(decoder, Mapping):
        if len(decoder) == 0:
            raise ValueError("decoder mapping must not be empty")
        decoder_map: dict[str, Decoder[Any, Any]] = {}
        for label, dec in decoder.items():
            if not isinstance(label, str) or not label.strip():
                raise ValueError(
                    f"decoder mapping keys must be non-empty strings, got {label!r}"
                )
            _validate_hard_decoder(dec, role=f"decoder[{label!r}]")
            decoder_map[label] = dec
        return True, decoder_map

    if isinstance(decoder, Sequence) and not isinstance(decoder, (str, bytes)):
        if len(decoder) == 0:
            raise ValueError("decoder sequence must not be empty")
        decoder_map = {}
        for idx, dec in enumerate(decoder):
            dec_name = _validate_hard_decoder(dec, role=f"decoder[{idx}]")
            if dec_name in decoder_map:
                raise ValueError(
                    f"Duplicate decoder name {dec_name!r} in decoder sequence; "
                    "pass a dict mapping distinct labels to decoders"
                )
            decoder_map[dec_name] = dec
        return True, decoder_map

    if isinstance(decoder, SoftDecoder):
        raise TypeError(
            f"Expected a hard Decoder, got SoftDecoder {type(decoder).__name__}; "
            "compose with a Discretizer via decoder.with_discretizer(...) or "
            "SoftToHardDecoder(...)"
        )
    raise TypeError(
        "Expected a Decoder, Sequence[Decoder], or Mapping[str, Decoder], "
        f"got {type(decoder).__name__}"
    )


def evaluate_results(
    results: stx.SimulationResults,
    readout: ReadoutSpec,
    problem: Problem[Any, Any, Any],
    instance: ProblemInstance,
    decoder: Decoder[Any, Any],
    sim_config: SimConfig = _DEFAULT_SIM_CONFIG,
    sim_stats: SimStats | None = None,
    *,
    decode_seed: int = 0,
    key: jax.Array | None = None,
) -> InstanceReport:
    """Decode and score existing ``stx.SimulationResults`` for a single instance."""
    if not isinstance(results, stx.SimulationResults):
        raise TypeError(
            f"Expected stochastix.SimulationResults, got {type(results).__name__}"
        )
    if not isinstance(readout, ReadoutSpec):
        raise TypeError(
            f"Expected a ReadoutSpec subclass, got {type(readout).__name__}"
        )
    if not isinstance(problem, Problem):
        raise TypeError(f"Expected a Problem subclass, got {type(problem).__name__}")
    if not isinstance(instance, ProblemInstance):
        raise TypeError(
            f"Expected a ProblemInstance subclass, got {type(instance).__name__}"
        )
    _validate_hard_decoder(decoder)
    if not isinstance(sim_config, SimConfig):
        raise TypeError(f"Expected a SimConfig, got {type(sim_config).__name__}")
    if sim_stats is not None and not isinstance(sim_stats, SimStats):
        raise TypeError(
            f"Expected sim_stats to be SimStats or None, got {type(sim_stats).__name__}"
        )

    x_arr = jnp.asarray(results.x)
    if (
        decoder.requires_trajectory
        and results.reactions is None
        and (x_arr.ndim < 2 or x_arr.shape[-2] <= 2)
    ):
        raise ValueError(
            f"Decoder {decoder.name!r} requires full trajectories, but simulation "
            "results contain endpoint-only data. Simulate with "
            "SimConfig(save_trajectory=True) or requires_trajectory=True."
        )

    if key is None:
        if isinstance(decode_seed, bool) or not isinstance(
            decode_seed, (int, np.integer)
        ):
            raise TypeError(
                f"decode_seed must be an integer, got {type(decode_seed).__name__}"
            )
        decode_key = jax.random.PRNGKey(int(decode_seed))
    else:
        if not isinstance(key, jax.Array):
            raise TypeError(
                f"key must be a JAX PRNG key array or None, got {type(key).__name__}"
            )
        decode_key = key

    decoded = decoder.decode(results, readout, key=decode_key, T=sim_config.T)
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

    resolved_stats = (
        sim_stats if sim_stats is not None else _fallback_sim_stats(results)
    )
    return build_instance_report(
        instance, resolved_stats, sim_config, decoded, eval_batch
    )


@overload
def evaluate_submission(
    submission: Submission[Any, Any],
    problem: Problem[Any, Any, Any],
    suite: BenchmarkSuite[Any],
    decoder: Decoder[Any, Any],
    sim_config: SimConfig = ...,
    validation_config: ValidationConfig = ...,
    decode_seed: int = 0,
) -> BenchmarkReport: ...


@overload
def evaluate_submission(
    submission: Submission[Any, Any],
    problem: Problem[Any, Any, Any],
    suite: BenchmarkSuite[Any],
    decoder: Sequence[Decoder[Any, Any]] | Mapping[str, Decoder[Any, Any]],
    sim_config: SimConfig = ...,
    validation_config: ValidationConfig = ...,
    decode_seed: int = 0,
) -> dict[str, BenchmarkReport]: ...


def evaluate_submission(
    submission: Submission[Any, Any],
    problem: Problem[Any, Any, Any],
    suite: BenchmarkSuite[Any],
    decoder: Decoder[Any, Any]
    | Sequence[Decoder[Any, Any]]
    | Mapping[str, Decoder[Any, Any]],
    sim_config: SimConfig = _DEFAULT_SIM_CONFIG,
    validation_config: ValidationConfig = _DEFAULT_VALIDATION_CONFIG,
    decode_seed: int = 0,
) -> BenchmarkReport | dict[str, BenchmarkReport]:
    """Build, validate, simulate, decode, and score a submission across a suite.

    When ``decoder`` is a single :class:`mcb.Decoder`, returns a
    :class:`mcb.BenchmarkReport`. When ``decoder`` is a sequence or mapping of
    decoders, each instance is simulated once and scored with every decoder,
    returning ``dict[str, BenchmarkReport]``.
    """
    if not isinstance(submission, Submission):
        hint = (
            " (wrap callables with mcb.FunctionSubmission(fn))"
            if callable(submission)
            else ""
        )
        raise TypeError(
            f"Expected a Submission subclass, got {type(submission).__name__}{hint}"
        )
    submission_name = _validate_nonempty_name(submission, "submission")

    if not isinstance(problem, Problem):
        raise TypeError(f"Expected a Problem subclass, got {type(problem).__name__}")
    problem_name = _validate_nonempty_name(problem, "problem")

    if not isinstance(suite, BenchmarkSuite):
        raise TypeError(f"Expected a BenchmarkSuite, got {type(suite).__name__}")
    _validate_nonempty_name(suite, "suite")

    multi_decoder, decoder_map = _resolve_decoder_map(decoder)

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
    needs_trajectory = any(dec.requires_trajectory for dec in decoder_map.values())

    reports_by_label: dict[str, list[InstanceReport]] = {
        label: [] for label in decoder_map
    }
    for idx, instance in enumerate(suite.instances):
        if not isinstance(instance, ProblemInstance):
            raise TypeError(
                f"Expected suite.instances[{idx}] to subclass ProblemInstance, "
                f"got {type(instance).__name__}"
            )
        inst_sim_key = jax.random.fold_in(base_sim_key, idx)
        inst_decode_key = jax.random.fold_in(base_decode_key, idx)
        system = submission.build(instance)
        x0_arr = validate_system(system, problem, instance, validation_config)
        results, sim_stats = simulate_system(
            system.network,
            x0_arr,
            sim_config,
            requires_trajectory=needs_trajectory,
            key=inst_sim_key,
        )
        for label, dec in decoder_map.items():
            reports_by_label[label].append(
                evaluate_results(
                    results,
                    system.readout,
                    problem,
                    instance,
                    dec,
                    sim_config,
                    sim_stats,
                    key=inst_decode_key,
                )
            )

    if not multi_decoder:
        single_label, single_decoder = next(iter(decoder_map.items()))
        return build_benchmark_report(
            reports_by_label[single_label],
            problem_name=problem_name,
            suite_name=suite.name,
            submission_name=submission_name,
            decoder_name=single_decoder.name,
            sim_config=sim_config,
            validation_config=validation_config,
        )

    return {
        label: build_benchmark_report(
            reports_by_label[label],
            problem_name=problem_name,
            suite_name=suite.name,
            submission_name=submission_name,
            decoder_name=dec.name,
            sim_config=sim_config,
            validation_config=validation_config,
        )
        for label, dec in decoder_map.items()
    }


__all__ = [
    "evaluate_results",
    "evaluate_submission",
]
