"""Graph Max-Cut problem definition, exact small-N solver, and suite generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import stochastix as stx

from mcb.types import BatchEvaluation

from .base import (
    BenchmarkSuite,
    DualRailReadout,
    Problem,
    ProblemInstance,
    _validate_edge_prob,
    _validate_instance_id,
    _validate_int_ge,
    _validate_n_instances,
    _validate_seed,
    _validate_undirected_edges,
    validate_dual_rail_readout,
)

_MAX_EXACT_VARS = 20
_EXACT_CHUNK_SIZE = 16_384


def _validate_edge_weights(weights: Any, n_edges: int) -> np.ndarray:
    """Validate and normalize positive edge weights to read-only ``float32``."""
    if weights is None:
        arr = np.ones((n_edges,), dtype=np.float32)
        arr.flags.writeable = False
        return arr

    raw = np.asarray(weights)
    if raw.ndim != 1 or raw.shape[0] != n_edges:
        raise ValueError(f"weights must have shape ({n_edges},), got {raw.shape}")
    if n_edges > 0:
        if (
            np.issubdtype(raw.dtype, np.bool_)
            or not np.issubdtype(raw.dtype, np.number)
            or np.issubdtype(raw.dtype, np.complexfloating)
        ):
            raise ValueError(f"weights must have a real numeric dtype, got {raw.dtype}")
        raw_f64 = raw.astype(np.float64, copy=False)
        if not np.all(np.isfinite(raw_f64)) or np.any(raw_f64 <= 0.0):
            raise ValueError("All edge weights must be finite and > 0.0")
        arr = raw_f64.astype(np.float32, copy=True)
    else:
        arr = np.empty((0,), dtype=np.float32)

    arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class MaxCutInstance(ProblemInstance):
    """Immutable weighted or unweighted undirected Graph Max-Cut instance."""

    instance_id: str
    n_vars: int
    edges: np.ndarray
    weights: np.ndarray | None = None
    optimal_cut: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "instance_id", _validate_instance_id(self.instance_id))
        n_vars = _validate_int_ge(self.n_vars, min_value=2, name="n_vars")
        object.__setattr__(self, "n_vars", n_vars)

        edges_arr = _validate_undirected_edges(self.edges, n_vars)
        object.__setattr__(self, "edges", edges_arr)

        weights_arr = _validate_edge_weights(self.weights, edges_arr.shape[0])
        object.__setattr__(self, "weights", weights_arr)

        if self.optimal_cut is not None:
            if isinstance(self.optimal_cut, bool) or not isinstance(
                self.optimal_cut, (int, float, np.integer, np.floating)
            ):
                raise TypeError(
                    f"optimal_cut must be a real number or None, got {type(self.optimal_cut).__name__}"
                )
            opt = float(self.optimal_cut)
            total_w = float(np.sum(weights_arr.astype(np.float64)))
            if not math.isfinite(opt):
                raise ValueError(
                    f"optimal_cut must be finite, got {self.optimal_cut!r}"
                )
            if edges_arr.shape[0] == 0:
                if opt != 0.0:
                    raise ValueError(
                        f"optimal_cut must be 0.0 for an empty graph, got {self.optimal_cut!r}"
                    )
            elif opt <= 0.0 or opt > total_w + 1e-4:
                raise ValueError(
                    f"optimal_cut must be in (0.0, {total_w}], got {self.optimal_cut!r}"
                )
            object.__setattr__(self, "optimal_cut", opt)

    @property
    def n_edges(self) -> int:
        """Number of undirected edges in the graph."""
        return int(self.edges.shape[0])

    @property
    def total_weight(self) -> float:
        """Sum of all edge weights."""
        assert self.weights is not None
        return float(np.sum(self.weights.astype(np.float64)))

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing this Max-Cut instance."""
        return {
            "instance_id": self.instance_id,
            "n_vars": self.n_vars,
            "n_edges": self.n_edges,
            "total_weight": self.total_weight,
            "optimal_cut": self.optimal_cut,
        }


def exact_max_cut_value(
    n_vars: int,
    edges: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Compute the exact Max-Cut value via vectorized brute force for ``n_vars <= 20``."""
    n_vars_int = _validate_int_ge(n_vars, min_value=2, name="n_vars")
    if n_vars_int > _MAX_EXACT_VARS:
        raise ValueError(
            f"exact_max_cut_value supports n_vars <= {_MAX_EXACT_VARS}, got {n_vars_int}; "
            "pass compute_optimal=False for larger graphs"
        )
    edges_arr = _validate_undirected_edges(edges, n_vars_int)
    weights_arr = _validate_edge_weights(weights, edges_arr.shape[0]).astype(np.float64)
    if edges_arr.shape[0] == 0:
        return 0.0

    u = edges_arr[:, 0]
    v = edges_arr[:, 1]
    n_other = n_vars_int - 1
    total_states = 1 << n_other
    shifts = np.arange(n_other, dtype=np.uint32)
    best = 0.0

    for start in range(0, total_states, _EXACT_CHUNK_SIZE):
        stop = min(total_states, start + _EXACT_CHUNK_SIZE)
        codes = np.arange(start, stop, dtype=np.uint32)[:, None]
        other_bits = ((codes >> shifts[None, :]) & 1).astype(np.uint8)
        bits = np.concatenate(
            [np.zeros((stop - start, 1), dtype=np.uint8), other_bits],
            axis=1,
        )
        cut_vals = (bits[:, u] != bits[:, v]) @ weights_arr
        chunk_max = float(np.max(cut_vals))
        best = max(best, chunk_max)

    return best


class MaxCutProblem(Problem[MaxCutInstance, jax.Array, DualRailReadout]):
    """Graph Max-Cut benchmark problem implementing readout validation and evaluation."""

    name: str = "maxcut"

    def validate_readout(
        self,
        readout: Any,
        network: stx.ReactionNetwork,
        instance: MaxCutInstance,
    ) -> None:
        """Verify ``readout`` is a valid DualRailReadout matching ``network`` and ``instance``."""
        validate_dual_rail_readout(readout, network, instance.n_vars)

    def evaluate_batch(
        self,
        instance: MaxCutInstance,
        assignments: jax.Array | np.ndarray | Any,
    ) -> BatchEvaluation:
        """Evaluate a batch of boolean partitions of shape ``(n_assignments, n_vars)``."""
        arr = jnp.asarray(assignments, dtype=jnp.bool_)
        if arr.ndim != 2:
            raise ValueError(
                f"assignments must be 2D with shape (n_assignments, n_vars), "
                f"got shape {arr.shape}"
            )
        if arr.shape[1] != instance.n_vars:
            raise ValueError(
                f"assignments has {arr.shape[1]} variables, expected {instance.n_vars}"
            )

        n_assignments = arr.shape[0]
        if n_assignments == 0:
            return BatchEvaluation(
                is_solved=jnp.empty(0, dtype=jnp.bool_),
                score=jnp.empty(0, dtype=jnp.float32),
                extra={
                    "cut_value": jnp.empty(0, dtype=jnp.float32),
                    "cut_fraction": jnp.empty(0, dtype=jnp.float32),
                },
            )

        if instance.n_edges == 0:
            return BatchEvaluation(
                is_solved=jnp.ones(n_assignments, dtype=jnp.bool_),
                score=jnp.ones(n_assignments, dtype=jnp.float32),
                extra={
                    "cut_value": jnp.zeros(n_assignments, dtype=jnp.float32),
                    "cut_fraction": jnp.ones(n_assignments, dtype=jnp.float32),
                },
            )

        edges = jnp.asarray(instance.edges, dtype=jnp.int32)
        assert instance.weights is not None
        weights = jnp.asarray(instance.weights, dtype=jnp.float32)

        is_cut = arr[:, edges[:, 0]] != arr[:, edges[:, 1]]
        cut_value = jnp.sum(is_cut.astype(jnp.float32) * weights[None, :], axis=-1)
        cut_fraction = jnp.clip(cut_value / float(instance.total_weight), 0.0, 1.0)

        if instance.optimal_cut is not None:
            opt = float(instance.optimal_cut)
            tol = 1e-5 * max(1.0, opt)
            is_solved = cut_value >= (opt - tol)
            score = (
                jnp.clip(cut_value / opt, 0.0, 1.0)
                if opt > 0.0
                else jnp.ones(n_assignments, dtype=jnp.float32)
            )
        else:
            is_solved = jnp.zeros(n_assignments, dtype=jnp.bool_)
            score = cut_fraction

        return BatchEvaluation(
            is_solved=is_solved,
            score=score,
            extra={
                "cut_value": cut_value,
                "cut_fraction": cut_fraction,
            },
        )


def generate_random_maxcut_instance(
    n_vars: int,
    edge_prob: float,
    rng: np.random.Generator,
    instance_id: str,
    *,
    weighted: bool = False,
    compute_optimal: bool = True,
) -> MaxCutInstance:
    """Generate a random Erdős–Rényi Max-Cut instance (optionally weighted/solved)."""
    n_vars_int = _validate_int_ge(n_vars, min_value=2, name="n_vars")
    p = _validate_edge_prob(edge_prob)
    if not isinstance(weighted, bool):
        raise TypeError(f"weighted must be a bool, got {type(weighted).__name__}")
    if not isinstance(compute_optimal, bool):
        raise TypeError(
            f"compute_optimal must be a bool, got {type(compute_optimal).__name__}"
        )

    u_all, v_all = np.triu_indices(n_vars_int, k=1)
    keep = rng.random(u_all.shape[0]) < p
    edges = np.column_stack([u_all[keep], v_all[keep]]).astype(np.int32)

    weights: np.ndarray | None = None
    if weighted and edges.shape[0] > 0:
        weights = rng.uniform(0.5, 2.0, size=edges.shape[0]).astype(np.float32)

    optimal_cut = (
        exact_max_cut_value(n_vars_int, edges, weights) if compute_optimal else None
    )
    return MaxCutInstance(
        instance_id=instance_id,
        n_vars=n_vars_int,
        edges=edges,
        weights=weights,
        optimal_cut=optimal_cut,
    )


def generate_random_maxcut_suite(
    n_vars: int,
    edge_prob: float = 0.5,
    n_instances: int = 10,
    seed: int = 0,
    *,
    weighted: bool = False,
    compute_optimal: bool = True,
    name: str | None = None,
) -> BenchmarkSuite[MaxCutInstance]:
    """Generate a deterministic BenchmarkSuite of random Max-Cut instances."""
    n_vars_int = _validate_int_ge(n_vars, min_value=2, name="n_vars")
    n_instances_int = _validate_n_instances(n_instances)
    p = _validate_edge_prob(edge_prob)
    seed_int = _validate_seed(seed)
    rng = np.random.default_rng(seed_int)

    instances = tuple(
        generate_random_maxcut_instance(
            n_vars=n_vars_int,
            edge_prob=p,
            rng=rng,
            instance_id=f"maxcut_{idx:04d}",
            weighted=weighted,
            compute_optimal=compute_optimal,
        )
        for idx in range(n_instances_int)
    )
    weight_tag = "weighted" if weighted else "unweighted"
    suite_name = (
        name if name is not None else f"random_maxcut_n{n_vars_int}_p{p:g}_{weight_tag}"
    )
    return BenchmarkSuite(
        name=suite_name,
        problem_name=MaxCutProblem.name,
        instances=instances,
        metadata={
            "n_vars": n_vars_int,
            "edge_prob": p,
            "n_instances": n_instances_int,
            "seed": seed_int,
            "weighted": weighted,
            "compute_optimal": compute_optimal,
        },
    )


__all__ = [
    "MaxCutInstance",
    "MaxCutProblem",
    "exact_max_cut_value",
    "generate_random_maxcut_instance",
    "generate_random_maxcut_suite",
]
