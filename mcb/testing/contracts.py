"""Contract verification helpers for custom mcb components."""

from __future__ import annotations

import functools
import json
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import stochastix as stx

from mcb.decoding.base import Decoder, Discretizer, SoftDecoder
from mcb.decoding.discretizers import ArgmaxDiscretizer, ThresholdDiscretizer
from mcb.evaluation.metrics import build_instance_report
from mcb.io.serialization import to_jsonable
from mcb.problems.base import Problem, ProblemInstance, ReadoutSpec
from mcb.problems.graph_coloring import GraphColoringInstance
from mcb.problems.hamiltonian_path import HamiltonianPathInstance
from mcb.problems.maxcut import MaxCutInstance
from mcb.problems.sat3 import (
    SAT3Instance,
    SAT3Problem,
    SAT3Readout,
    generate_random_3sat_instance,
)
from mcb.problems.subgraph_iso import SubgraphIsoInstance
from mcb.problems.xorsat3 import XORSAT3Instance
from mcb.simulation.runner import simulate_system
from mcb.submissions.base import Submission
from mcb.types import (
    BatchEvaluation,
    DecodedBatch,
    MolecularSystem,
    SimConfig,
    SimStats,
    ValidationConfig,
)
from mcb.validation.checks import ValidationError, canonicalize_x0, validate_system


class ContractError(AssertionError):
    """Raised when a custom component violates an mcb interface contract."""


def _require_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{label} must be a non-empty string, got {value!r}")
    return value


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{label} must be a bool, got {type(value).__name__}")
    return value


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, (jax.Array, np.ndarray)) or isinstance(b, (jax.Array, np.ndarray)):
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(_values_equal(x, y) for x, y in zip(a, b, strict=True))
        )
    return bool(a == b)


def _assert_trees_equal(lhs: Any, rhs: Any, label: str) -> None:
    if isinstance(lhs, DecodedBatch) and isinstance(rhs, DecodedBatch):
        _assert_trees_equal(
            (lhs.assignments, lhs.replicate_ids, lhs.valid, lhs.probs),
            (rhs.assignments, rhs.replicate_ids, rhs.valid, rhs.probs),
            label,
        )
        if not _values_equal(lhs.metadata, rhs.metadata):
            raise ContractError(
                f"{label} metadata is non-deterministic for identical inputs/keys"
            )
        return

    lhs_leaves, lhs_def = jax.tree_util.tree_flatten(lhs)
    rhs_leaves, rhs_def = jax.tree_util.tree_flatten(rhs)
    if lhs_def != rhs_def:
        raise ContractError(f"{label} PyTree structure differs between identical runs")
    for idx, (a, b) in enumerate(zip(lhs_leaves, rhs_leaves, strict=True)):
        a_np = np.asarray(a)
        b_np = np.asarray(b)
        if not np.array_equal(a_np, b_np):
            raise ContractError(
                f"{label} leaf {idx} is non-deterministic for identical inputs/keys"
            )


def _check_readout_species(readout: ReadoutSpec, network: stx.ReactionNetwork) -> None:
    names = readout.species_names()
    if not isinstance(names, tuple) or not all(isinstance(s, str) for s in names):
        raise ContractError(
            f"readout.species_names() must return a tuple[str, ...], got {names!r}"
        )
    net_species = set(network.species)
    missing = [s for s in names if s not in net_species]
    if missing:
        raise ContractError(
            f"readout.species_names() contains unknown network species {missing!r}"
        )


def _check_replicate_ids_array(
    rep_ids: Any,
    n_assignments: int,
    n_replicates: int | None,
    label: str,
) -> jax.Array:
    arr = jnp.asarray(rep_ids)
    if not jnp.issubdtype(arr.dtype, jnp.integer):
        raise ContractError(f"{label} must have an integer dtype, got {arr.dtype}")
    if arr.shape != (n_assignments,):
        raise ContractError(
            f"{label} must have shape {(n_assignments,)}, got {arr.shape}"
        )
    if n_assignments > 0:
        min_id = int(jnp.min(arr))
        max_id = int(jnp.max(arr))
        if min_id < 0 or (n_replicates is not None and max_id >= n_replicates):
            bound = f"[0, {n_replicates})" if n_replicates is not None else "[0, inf)"
            raise ContractError(
                f"{label} entries must be in {bound}, got [{min_id}, {max_id}]"
            )
    return arr


def _check_valid_mask(valid: Any, n_assignments: int, label: str) -> jax.Array:
    arr = jnp.asarray(valid)
    if arr.dtype != jnp.bool_:
        raise ContractError(f"{label} must have bool dtype, got {arr.dtype}")
    if arr.shape != (n_assignments,):
        raise ContractError(
            f"{label} must have shape {(n_assignments,)}, got {arr.shape}"
        )
    return arr


def _default_sat3_instance(n_vars: int = 4) -> SAT3Instance:
    return generate_random_3sat_instance(
        n_vars=n_vars,
        alpha=1.5,
        rng=np.random.default_rng(0),
        instance_id="contract_sat3",
    )


@functools.lru_cache(maxsize=8)
def _simulate_binary_fixture(
    *,
    n_vars: int = 4,
    n_replicates: int = 4,
    T: float = 1.0,
    requires_trajectory: bool = False,
) -> tuple[SAT3Instance, SAT3Readout, stx.SimulationResults, SimConfig, SimStats]:
    instance = _default_sat3_instance(n_vars=n_vars)
    pairs = tuple((f"x{i}_T", f"x{i}_F") for i in range(1, n_vars + 1))
    reactions: list[stx.Reaction] = []
    x0_dict: dict[str, float] = {}
    for t_name, f_name in pairs:
        reactions.append(
            stx.Reaction(f"{f_name} -> {t_name}", stx.kinetics.MassAction(k=2.0))
        )
        reactions.append(
            stx.Reaction(f"{t_name} -> {f_name}", stx.kinetics.MassAction(k=1.0))
        )
        x0_dict[t_name] = 3.0
        x0_dict[f_name] = 3.0
    network = stx.ReactionNetwork(reactions)
    readout = SAT3Readout(var_species=pairs)
    sim_cfg = SimConfig(
        T=T,
        max_steps=50,
        n_replicates=n_replicates,
        sim_seed=0,
        save_trajectory=requires_trajectory,
        save_propensities=False,
    )
    x0_arr = canonicalize_x0(x0_dict, network.species)
    results, sim_stats = simulate_system(
        network,
        x0_arr,
        sim_cfg,
        requires_trajectory=requires_trajectory,
        key=jax.random.PRNGKey(0),
    )
    return instance, readout, results, sim_cfg, sim_stats


def check_submission_contract(
    submission: Submission[Any, Any],
    problem: Problem[Any, Any, Any] | None = None,
    instance: ProblemInstance | None = None,
    validation_config: ValidationConfig | None = None,
    *,
    run_simulation: bool = True,
    sim_config: SimConfig | None = None,
) -> MolecularSystem[Any]:
    """Verify that ``submission`` obeys the :class:`mcb.Submission` contract."""
    if (problem is None) != (instance is None):
        raise ValueError(
            "Provide both 'problem' and 'instance', or neither to use the default 3-SAT fixture"
        )
    if not isinstance(submission, Submission):
        raise ContractError(
            f"Expected submission to subclass Submission, got {type(submission).__name__}"
        )
    _require_nonempty_str(getattr(submission, "name", None), "submission.name")

    target_problem: Problem[Any, Any, Any] = (
        problem if problem is not None else SAT3Problem()
    )
    target_instance: ProblemInstance = (
        instance if instance is not None else _default_sat3_instance(n_vars=4)
    )
    val_cfg = validation_config if validation_config is not None else ValidationConfig()

    system = submission.build(target_instance)
    if not isinstance(system, MolecularSystem):
        raise ContractError(
            f"submission.build must return MolecularSystem, got {type(system).__name__}"
        )
    if not isinstance(system.readout, ReadoutSpec):
        raise ContractError(
            f"system.readout must subclass ReadoutSpec, got {type(system.readout).__name__}"
        )
    if not isinstance(system.metadata, dict):
        raise ContractError(
            f"system.metadata must be a dict, got {type(system.metadata).__name__}"
        )

    try:
        x0_arr = validate_system(system, target_problem, target_instance, val_cfg)
    except (ValidationError, TypeError, ValueError) as exc:
        raise ContractError(f"validate_system failed: {exc}") from exc
    _check_readout_species(system.readout, system.network)

    if run_simulation:
        cfg = (
            sim_config
            if sim_config is not None
            else SimConfig(T=1.0, max_steps=50, n_replicates=4, sim_seed=0)
        )
        results, sim_stats = simulate_system(
            system.network,
            x0_arr,
            cfg,
            requires_trajectory=False,
            key=jax.random.PRNGKey(cfg.sim_seed),
        )
        if not np.all(np.isfinite(np.asarray(results.x))):
            raise ContractError("Simulated species counts contain non-finite values")
        if not np.all(np.isfinite(np.asarray(results.t))):
            raise ContractError("Simulated time points contain non-finite values")
        if sim_stats.n_replicates != cfg.n_replicates or not math.isfinite(
            sim_stats.mean_final_time
        ):
            raise ContractError(f"Invalid SimStats produced: {sim_stats!r}")

    return system


def check_discretizer_contract(
    discretizer: Discretizer[Any],
    *,
    probs: jax.Array | np.ndarray | None = None,
    key: jax.Array | None = None,
    check_determinism: bool = True,
) -> tuple[Any, jax.Array | None, jax.Array | None]:
    """Verify that ``discretizer`` obeys the :class:`mcb.Discretizer` contract."""
    if not isinstance(discretizer, Discretizer):
        raise ContractError(
            f"Expected discretizer to subclass Discretizer, got {type(discretizer).__name__}"
        )
    _require_nonempty_str(getattr(discretizer, "name", None), "discretizer.name")
    prng_key = key if key is not None else jax.random.PRNGKey(0)

    def _run_case(
        prob_arr: jax.Array, *, expect_unbatched: bool = False
    ) -> tuple[Any, jax.Array | None, jax.Array | None]:
        out1 = discretizer.discretize(prob_arr, key=prng_key)
        if not isinstance(out1, tuple) or len(out1) != 3:
            raise ContractError(
                f"discretizer.discretize must return a 3-tuple, got {out1!r}"
            )
        assigns, rep_ids, valid = out1
        assigns_arr = jnp.asarray(assigns)
        if assigns_arr.ndim < 1:
            raise ContractError(
                f"discretize assignments must be at least 1D, got shape {assigns_arr.shape}"
            )
        n_assignments = int(assigns_arr.shape[0])

        checked_rep_ids: jax.Array | None
        if rep_ids is None:
            checked_rep_ids = None
        else:
            if prob_arr.ndim == 1:
                raise ContractError(
                    "discretizer must return replicate_ids=None for 1D unbatched probs"
                )
            checked_rep_ids = _check_replicate_ids_array(
                rep_ids,
                n_assignments,
                int(prob_arr.shape[0]),
                "discretizer replicate_ids",
            )
        if expect_unbatched and checked_rep_ids is not None:
            raise ContractError(
                "discretizer must return replicate_ids=None for 1D probabilities"
            )

        checked_valid = (
            None
            if valid is None
            else _check_valid_mask(valid, n_assignments, "discretizer valid")
        )

        if check_determinism:
            out2 = discretizer.discretize(prob_arr, key=prng_key)
            _assert_trees_equal(out1, out2, "discretizer.discretize")

        return assigns, checked_rep_ids, checked_valid

    if probs is None:
        probs_1d = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=jnp.float32)
        assigns_1d, _, _ = _run_case(probs_1d, expect_unbatched=True)
        if jnp.asarray(assigns_1d).ndim != 2 or jnp.asarray(assigns_1d).shape[1] != 5:
            raise ContractError(
                "Expected shape (n_assignments, 5) for 1D probs input, "
                f"got {jnp.asarray(assigns_1d).shape}"
            )
        probs_2d = jnp.array(
            [
                [0.1, 0.9, 0.5, 0.2, 0.8],
                [0.9, 0.1, 0.5, 0.8, 0.2],
                [0.0, 1.0, 0.4, 0.6, 0.3],
                [0.6, 0.4, 0.7, 0.3, 0.5],
            ],
            dtype=jnp.float32,
        )
        batched_out = _run_case(probs_2d)
        assigns_2d = jnp.asarray(batched_out[0])
        if assigns_2d.ndim != 2 or assigns_2d.shape[1] != 5:
            raise ContractError(
                "Expected shape (n_assignments, 5) for 2D probs input, "
                f"got {assigns_2d.shape}"
            )
        return batched_out

    return _run_case(jnp.asarray(probs))


def check_decoder_contract(
    decoder: Decoder[Any, Any],
    *,
    readout: ReadoutSpec | None = None,
    results: stx.SimulationResults | None = None,
    T: float = 1.0,
    n_vars: int = 4,
    n_replicates: int = 4,
    key: jax.Array | None = None,
    problem: Problem[Any, Any, Any] | None = None,
    instance: ProblemInstance | None = None,
    check_report: bool | None = None,
) -> DecodedBatch[Any]:
    """Verify that ``decoder`` obeys the :class:`mcb.Decoder` contract."""
    if (readout is None) != (results is None):
        raise ValueError("Provide both 'readout' and 'results', or neither")
    if (problem is None) != (instance is None):
        raise ValueError("Provide both 'problem' and 'instance', or neither")

    if not isinstance(decoder, Decoder):
        raise ContractError(
            f"Expected decoder to subclass Decoder, got {type(decoder).__name__}"
        )
    _require_nonempty_str(getattr(decoder, "name", None), "decoder.name")
    req_traj = _require_bool(
        getattr(decoder, "requires_trajectory", None),
        "decoder.requires_trajectory",
    )

    using_default_fixture = results is None
    if using_default_fixture:
        fix_inst, fix_readout, fix_res, sim_cfg, sim_stats = _simulate_binary_fixture(
            n_vars=n_vars,
            n_replicates=n_replicates,
            T=T,
            requires_trajectory=req_traj,
        )
        target_readout: ReadoutSpec = fix_readout
        target_results: stx.SimulationResults = fix_res
        inferred_replicates = n_replicates
        target_problem: Problem[Any, Any, Any] | None = (
            problem if problem is not None else SAT3Problem()
        )
        target_instance: ProblemInstance | None = (
            instance if instance is not None else fix_inst
        )
    else:
        assert readout is not None and results is not None
        target_readout = readout
        target_results = results
        inferred_replicates = int(results.x.shape[0]) if results.x.ndim >= 3 else 1
        sim_cfg = SimConfig(
            T=T,
            max_steps=50,
            n_replicates=inferred_replicates,
            sim_seed=0,
            save_trajectory=req_traj,
        )
        sim_stats = SimStats(
            n_species=len(results.species or ()),
            n_reactions=1,
            total_initial_molecules=0.0,
            n_replicates=inferred_replicates,
            overflow_rate=0.0,
            mean_final_time=float(T),
            mean_steps=0.0 if req_traj else None,
            wall_time_s=0.0,
        )
        target_problem = problem
        target_instance = instance

    prng_key = key if key is not None else jax.random.PRNGKey(0)
    decoded1 = decoder.decode(target_results, target_readout, key=prng_key, T=T)
    decoded2 = decoder.decode(target_results, target_readout, key=prng_key, T=T)
    if not isinstance(decoded1, DecodedBatch) or not isinstance(decoded2, DecodedBatch):
        raise ContractError(
            f"decoder.decode must return DecodedBatch, got {type(decoded1).__name__}"
        )

    _assert_trees_equal(decoded1, decoded2, "decoder.decode")
    if not isinstance(decoded1.metadata, dict):
        raise ContractError(
            f"decoded.metadata must be a dict, got {type(decoded1.metadata).__name__}"
        )

    assigns = jnp.asarray(decoded1.assignments)
    if assigns.ndim < 1:
        raise ContractError(
            f"decoded.assignments must be at least 1D, got shape {assigns.shape}"
        )
    n_assignments = int(assigns.shape[0])
    if using_default_fixture and (assigns.ndim != 2 or assigns.shape[1] != n_vars):
        raise ContractError(
            f"Expected decoded.assignments shape (n_assignments, {n_vars}), "
            f"got {assigns.shape}"
        )

    if decoded1.replicate_ids is not None:
        _check_replicate_ids_array(
            decoded1.replicate_ids,
            n_assignments,
            inferred_replicates,
            "decoded.replicate_ids",
        )
    if decoded1.valid is not None:
        _check_valid_mask(decoded1.valid, n_assignments, "decoded.valid")
    if decoded1.probs is not None:
        probs_arr = jnp.asarray(decoded1.probs)
        if not jnp.issubdtype(probs_arr.dtype, jnp.floating) or not bool(
            jnp.all(jnp.isfinite(probs_arr))
        ):
            raise ContractError(
                "decoded.probs must contain finite floating-point values"
            )

    decoded_none_t = decoder.decode(
        target_results, target_readout, key=prng_key, T=None
    )
    if not isinstance(decoded_none_t, DecodedBatch):
        raise ContractError(
            "decoder.decode(..., T=None) must return DecodedBatch, "
            f"got {type(decoded_none_t).__name__}"
        )
    if not isinstance(decoded_none_t.metadata, dict):
        raise ContractError(
            "decoder.decode(..., T=None).metadata must be a dict, "
            f"got {type(decoded_none_t.metadata).__name__}"
        )
    if jnp.asarray(decoded_none_t.assignments).shape != assigns.shape:
        raise ContractError(
            "decoder.decode(..., T=None) changed assignments shape from "
            f"{assigns.shape} to {jnp.asarray(decoded_none_t.assignments).shape}"
        )
    if decoded_none_t.replicate_ids is not None:
        _check_replicate_ids_array(
            decoded_none_t.replicate_ids,
            n_assignments,
            inferred_replicates,
            "decoded(..., T=None).replicate_ids",
        )
    if decoded_none_t.valid is not None:
        _check_valid_mask(
            decoded_none_t.valid, n_assignments, "decoded(..., T=None).valid"
        )

    do_report = (
        check_report
        if check_report is not None
        else (target_problem is not None and target_instance is not None)
    )
    if do_report:
        if target_problem is None or target_instance is None:
            raise ValueError(
                "check_report=True requires both 'problem' and 'instance' "
                "when custom results are passed"
            )
        try:
            eval_batch = target_problem.evaluate_batch(
                target_instance, decoded1.assignments
            )
            report = build_instance_report(
                target_instance, sim_stats, sim_cfg, decoded1, eval_batch
            )
            json.dumps(to_jsonable(report), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ContractError(
                f"Decoder output failed downstream evaluation/reporting: {exc}"
            ) from exc

    return decoded1


def check_soft_decoder_contract(
    soft_decoder: SoftDecoder[Any],
    *,
    readout: ReadoutSpec | None = None,
    results: stx.SimulationResults | None = None,
    T: float = 1.0,
    n_vars: int = 4,
    n_replicates: int = 4,
    discretizer: Discretizer[Any] | None = None,
    key: jax.Array | None = None,
    problem: Problem[Any, Any, Any] | None = None,
    instance: ProblemInstance | None = None,
    check_report: bool | None = None,
) -> jax.Array:
    """Verify that ``soft_decoder`` obeys the :class:`mcb.SoftDecoder` contract."""
    if (readout is None) != (results is None):
        raise ValueError("Provide both 'readout' and 'results', or neither")
    if (problem is None) != (instance is None):
        raise ValueError("Provide both 'problem' and 'instance', or neither")

    if not isinstance(soft_decoder, SoftDecoder):
        raise ContractError(
            f"Expected soft_decoder to subclass SoftDecoder, got {type(soft_decoder).__name__}"
        )
    _require_nonempty_str(getattr(soft_decoder, "name", None), "soft_decoder.name")
    req_traj = _require_bool(
        getattr(soft_decoder, "requires_trajectory", None),
        "soft_decoder.requires_trajectory",
    )

    using_default_fixture = results is None
    if using_default_fixture:
        fix_inst, fix_readout, fix_res, _, _ = _simulate_binary_fixture(
            n_vars=n_vars,
            n_replicates=n_replicates,
            T=T,
            requires_trajectory=req_traj,
        )
        target_readout: ReadoutSpec = fix_readout
        target_results: stx.SimulationResults = fix_res
        target_problem: Problem[Any, Any, Any] | None = (
            problem if problem is not None else SAT3Problem()
        )
        target_instance: ProblemInstance | None = (
            instance if instance is not None else fix_inst
        )
    else:
        assert readout is not None and results is not None
        target_readout = readout
        target_results = results
        target_problem = problem
        target_instance = instance

    probs_t = jnp.asarray(
        soft_decoder.decode_probs(target_results, target_readout, T=T)
    )
    probs_none = jnp.asarray(
        soft_decoder.decode_probs(target_results, target_readout, T=None)
    )

    if not jnp.issubdtype(probs_t.dtype, jnp.floating):
        raise ContractError(
            f"decode_probs must return floating probabilities, got dtype {probs_t.dtype}"
        )
    if probs_t.ndim not in (1, 2, 3):
        raise ContractError(
            f"decode_probs must return 1D, 2D, or 3D probabilities, got shape {probs_t.shape}"
        )
    if probs_none.shape != probs_t.shape:
        raise ContractError(
            f"decode_probs(..., T=None) returned shape {probs_none.shape}, "
            f"expected {probs_t.shape}"
        )
    if using_default_fixture:
        expected_1d = (n_vars,)
        expected_2d = (n_replicates, n_vars)
        if probs_t.shape not in (expected_1d, expected_2d):
            raise ContractError(
                f"Expected binary soft probs shape {expected_1d} or {expected_2d}, "
                f"got {probs_t.shape}"
            )
    if not bool(jnp.all(jnp.isfinite(probs_t))) or bool(
        jnp.any((probs_t < 0.0) | (probs_t > 1.0))
    ):
        raise ContractError("decode_probs values must be finite and in [0.0, 1.0]")
    if not bool(jnp.all(jnp.isfinite(probs_none))) or bool(
        jnp.any((probs_none < 0.0) | (probs_none > 1.0))
    ):
        raise ContractError(
            "decode_probs(..., T=None) values must be finite and in [0.0, 1.0]"
        )

    disc = (
        discretizer
        if discretizer is not None
        else (ArgmaxDiscretizer() if probs_t.ndim == 3 else ThresholdDiscretizer())
    )
    composed = soft_decoder.with_discretizer(disc)
    check_decoder_contract(
        composed,
        readout=target_readout,
        results=target_results,
        T=T,
        n_vars=n_vars,
        n_replicates=n_replicates,
        key=key,
        problem=target_problem,
        instance=target_instance,
        check_report=check_report,
    )
    return probs_t


def check_problem_contract(
    problem: Problem[Any, Any, Any],
    instance: ProblemInstance,
    system: MolecularSystem[Any],
    *,
    valid_assignments: Any = None,
) -> BatchEvaluation:
    """Verify that ``problem``, ``instance``, and ``system`` obey the problem contracts."""
    if not isinstance(problem, Problem):
        raise ContractError(
            f"Expected problem to subclass Problem, got {type(problem).__name__}"
        )
    _require_nonempty_str(getattr(problem, "name", None), "problem.name")

    if not isinstance(instance, ProblemInstance):
        raise ContractError(
            f"Expected instance to subclass ProblemInstance, got {type(instance).__name__}"
        )
    _require_nonempty_str(
        getattr(instance, "instance_id", None), "instance.instance_id"
    )

    metadata = instance.to_metadata()
    if not isinstance(metadata, dict):
        raise ContractError(
            f"instance.to_metadata() must return a dict, got {type(metadata).__name__}"
        )
    try:
        json.dumps(metadata, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractError(
            f"instance.to_metadata() is not strictly JSON-serializable: {exc}"
        ) from exc

    if not isinstance(system, MolecularSystem):
        raise ContractError(
            f"Expected system to be MolecularSystem, got {type(system).__name__}"
        )
    if not isinstance(system.readout, ReadoutSpec):
        raise ContractError(
            f"Expected system.readout to subclass ReadoutSpec, got {type(system.readout).__name__}"
        )

    try:
        validate_system(system, problem, instance)
    except (ValidationError, TypeError, ValueError) as exc:
        raise ContractError(f"validate_system failed: {exc}") from exc
    _check_readout_species(system.readout, system.network)

    if valid_assignments is None:
        if isinstance(instance, (SAT3Instance, XORSAT3Instance, MaxCutInstance)):
            assigns = jnp.zeros((3, instance.n_vars), dtype=jnp.bool_)
        elif isinstance(instance, (GraphColoringInstance, HamiltonianPathInstance)):
            assigns = jnp.zeros((3, instance.n_vars), dtype=jnp.int32)
        elif isinstance(instance, SubgraphIsoInstance):
            assigns = jnp.zeros((3, instance.n_pattern), dtype=jnp.int32)
        else:
            raise ValueError(
                "valid_assignments must be provided for custom problem instances"
            )
    else:
        assigns = valid_assignments

    assigns_arr = jnp.asarray(assigns)
    if assigns_arr.ndim < 1:
        raise ValueError(
            f"valid_assignments must be at least 1D, got shape {assigns_arr.shape}"
        )
    n_expected = int(assigns_arr.shape[0])
    eval_batch = problem.evaluate_batch(instance, assigns)
    if not isinstance(eval_batch, BatchEvaluation):
        raise ContractError(
            f"evaluate_batch must return BatchEvaluation, got {type(eval_batch).__name__}"
        )
    is_solved = jnp.asarray(eval_batch.is_solved)
    score = jnp.asarray(eval_batch.score)
    if is_solved.dtype != jnp.bool_ or is_solved.shape != (n_expected,):
        raise ContractError(
            f"BatchEvaluation.is_solved must have bool dtype and shape {(n_expected,)}, "
            f"got dtype={is_solved.dtype}, shape={is_solved.shape}"
        )
    if (
        not jnp.issubdtype(score.dtype, jnp.number)
        or jnp.issubdtype(score.dtype, jnp.complexfloating)
        or score.shape != (n_expected,)
    ):
        raise ContractError(
            f"BatchEvaluation.score must be real numeric with shape {(n_expected,)}, "
            f"got dtype={score.dtype}, shape={score.shape}"
        )
    if n_expected > 0 and not bool(jnp.all(jnp.isfinite(score))):
        raise ContractError("BatchEvaluation.score must contain finite values")
    if not isinstance(eval_batch.extra, dict):
        raise ContractError(
            f"BatchEvaluation.extra must be a dict, got {type(eval_batch.extra).__name__}"
        )
    for k, v in eval_batch.extra.items():
        v_arr = jnp.asarray(v)
        if v_arr.shape != (n_expected,):
            raise ContractError(
                f"BatchEvaluation.extra[{k!r}] must have shape {(n_expected,)}, "
                f"got {v_arr.shape}"
            )

    empty_batch = problem.evaluate_batch(instance, assigns[:0])
    if not isinstance(empty_batch, BatchEvaluation):
        raise ContractError(
            "evaluate_batch on empty batch must return BatchEvaluation, "
            f"got {type(empty_batch).__name__}"
        )
    empty_solved = jnp.asarray(empty_batch.is_solved)
    empty_score = jnp.asarray(empty_batch.score)
    if empty_solved.dtype != jnp.bool_ or empty_solved.shape != (0,):
        raise ContractError(
            "Empty evaluate_batch must return bool is_solved of shape (0,), "
            f"got dtype={empty_solved.dtype}, shape={empty_solved.shape}"
        )
    if (
        not jnp.issubdtype(empty_score.dtype, jnp.number)
        or jnp.issubdtype(empty_score.dtype, jnp.complexfloating)
        or empty_score.shape != (0,)
    ):
        raise ContractError(
            "Empty evaluate_batch must return real numeric score of shape (0,), "
            f"got dtype={empty_score.dtype}, shape={empty_score.shape}"
        )
    if not isinstance(empty_batch.extra, dict):
        raise ContractError(
            f"Empty BatchEvaluation.extra must be a dict, got {type(empty_batch.extra).__name__}"
        )
    for k, v in empty_batch.extra.items():
        v_arr = jnp.asarray(v)
        if v_arr.shape != (0,):
            raise ContractError(
                f"Empty BatchEvaluation.extra[{k!r}] must have shape (0,), "
                f"got {v_arr.shape}"
            )

    sim_cfg = SimConfig(T=1.0, max_steps=10, n_replicates=max(1, n_expected))
    sim_stats = SimStats(
        n_species=system.network.n_species,
        n_reactions=system.network.n_reactions,
        total_initial_molecules=0.0,
        n_replicates=max(1, n_expected),
        overflow_rate=0.0,
        mean_final_time=1.0,
        mean_steps=None,
        wall_time_s=0.0,
    )
    decoded = DecodedBatch(assignments=assigns, replicate_ids=None)
    try:
        report = build_instance_report(
            instance, sim_stats, sim_cfg, decoded, eval_batch
        )
        json.dumps(to_jsonable(report), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractError(
            f"Problem output failed build_instance_report/JSON serialization: {exc}"
        ) from exc

    return eval_batch


__all__ = [
    "ContractError",
    "check_decoder_contract",
    "check_discretizer_contract",
    "check_problem_contract",
    "check_soft_decoder_contract",
    "check_submission_contract",
]
