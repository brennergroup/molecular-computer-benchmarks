"""Hamiltonian Path / Cycle problem definition, validation, and suite generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import stochastix as stx

from mcb.types import BatchEvaluation

from .base import (
    BenchmarkSuite,
    OneHotReadout,
    Problem,
    ProblemInstance,
    _edges_to_adj_matrix,
    _validate_bool_flag,
    _validate_directed_edges,
    _validate_edge_prob,
    _validate_instance_id,
    _validate_int_ge,
    _validate_n_instances,
    _validate_seed,
    _validate_undirected_edges,
    validate_one_hot_readout,
)

DEFAULT_HAMILTONIAN_PATH_N_VARS: int = 7
DEFAULT_HAMILTONIAN_PATH_EDGE_PROB: float = 0.35


def _validate_optional_vertex(value: Any, n_vars: int, *, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be an integer or None, got {type(value).__name__}"
        )
    idx = int(value)
    if not (0 <= idx < n_vars):
        raise ValueError(f"{name} must satisfy 0 <= {name} < {n_vars}, got {idx}")
    return idx


def _resolve_pin_endpoints(pin_endpoints: Any, *, cycle: bool) -> bool:
    if pin_endpoints is None:
        return not cycle
    pin_flag = _validate_bool_flag(pin_endpoints, name="pin_endpoints")
    if cycle and pin_flag:
        raise ValueError("pin_endpoints=True cannot be combined with cycle=True")
    return pin_flag


@dataclass(frozen=True)
class HamiltonianPathInstance(ProblemInstance):
    """Immutable Hamiltonian Path / Cycle problem instance.

    Defaults follow Adleman's directed Hamiltonian Path setting (``directed=True``,
    ``cycle=False``) with optional pinned ``start`` / ``end`` endpoints. A candidate
    assignment is a vertex sequence ``(v_0, ..., v_{n_vars-1})`` of length ``n_vars``
    with entries in ``0..n_vars-1``.
    """

    instance_id: str
    n_vars: int
    edges: np.ndarray
    directed: bool = True
    cycle: bool = False
    start: int | None = None
    end: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "instance_id", _validate_instance_id(self.instance_id))
        directed = _validate_bool_flag(self.directed, name="directed")
        cycle = _validate_bool_flag(self.cycle, name="cycle")
        min_vars = 3 if (cycle and not directed) else 2
        n_vars = _validate_int_ge(self.n_vars, min_value=min_vars, name="n_vars")
        edges_arr = (
            _validate_directed_edges(self.edges, n_vars)
            if directed
            else _validate_undirected_edges(self.edges, n_vars)
        )
        start = _validate_optional_vertex(self.start, n_vars, name="start")
        end = _validate_optional_vertex(self.end, n_vars, name="end")
        if cycle and (start is not None or end is not None):
            raise ValueError("start and end endpoints cannot be set when cycle=True")
        if start is not None and end is not None and start == end:
            raise ValueError(f"start and end must be distinct vertices, got {start}")

        object.__setattr__(self, "n_vars", n_vars)
        object.__setattr__(self, "edges", edges_arr)
        object.__setattr__(self, "directed", directed)
        object.__setattr__(self, "cycle", cycle)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def n_edges(self) -> int:
        """Number of edges in the graph."""
        return int(self.edges.shape[0])

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing this Hamiltonian Path instance."""
        return {
            "instance_id": self.instance_id,
            "n_vars": self.n_vars,
            "n_edges": self.n_edges,
            "directed": self.directed,
            "cycle": self.cycle,
            "start": self.start,
            "end": self.end,
        }


class HamiltonianPathProblem(
    Problem[HamiltonianPathInstance, jax.Array, OneHotReadout]
):
    """Hamiltonian Path / Cycle benchmark problem (directed or undirected)."""

    name: str = "hamiltonian_path"

    def validate_readout(
        self,
        readout: Any,
        network: stx.ReactionNetwork,
        instance: HamiltonianPathInstance,
    ) -> None:
        """Verify ``readout`` is a valid OneHotReadout matching ``network`` and ``instance``."""
        validate_one_hot_readout(
            readout,
            network,
            instance.n_vars,
            instance.n_vars,
        )

    def evaluate_batch(
        self,
        instance: HamiltonianPathInstance,
        assignments: jax.Array | np.ndarray | Any,
    ) -> BatchEvaluation:
        """Evaluate a batch of vertex orderings of shape ``(n_assignments, n_vars)``."""
        raw = jnp.asarray(assignments)
        if not jnp.issubdtype(raw.dtype, jnp.integer):
            raise ValueError(
                f"assignments must have an integer dtype (not bool/float), got {raw.dtype}"
            )
        if raw.ndim != 2:
            raise ValueError(
                f"assignments must be 2D with shape (n_assignments, n_vars), "
                f"got shape {raw.shape}"
            )
        if raw.shape[1] != instance.n_vars:
            raise ValueError(
                f"assignments has {raw.shape[1]} steps, expected {instance.n_vars}"
            )

        n_assignments = raw.shape[0]
        if (
            not isinstance(raw, jax.core.Tracer)
            and n_assignments > 0
            and (bool(jnp.any(raw < 0)) or bool(jnp.any(raw >= instance.n_vars)))
        ):
            raise ValueError(
                f"All vertex assignments must satisfy 0 <= v < {instance.n_vars}"
            )
        arr = raw.astype(jnp.int32)

        if n_assignments == 0:
            return BatchEvaluation(
                is_solved=jnp.empty(0, dtype=jnp.bool_),
                score=jnp.empty(0, dtype=jnp.float32),
                extra={
                    "collisions": jnp.empty(0, dtype=jnp.int32),
                    "edge_violations": jnp.empty(0, dtype=jnp.int32),
                    "endpoint_violations": jnp.empty(0, dtype=jnp.int32),
                },
            )

        pair_u, pair_v = np.triu_indices(instance.n_vars, k=1)
        n_pairs = int(pair_u.shape[0])
        pair_distinct = (
            arr[:, jnp.asarray(pair_u, dtype=jnp.int32)]
            != arr[:, jnp.asarray(pair_v, dtype=jnp.int32)]
        )
        injective_pairs = jnp.sum(pair_distinct, axis=-1, dtype=jnp.int32)
        collisions = jnp.int32(n_pairs) - injective_pairs

        n_edge_constraints = instance.n_vars if instance.cycle else instance.n_vars - 1
        if instance.n_edges == 0:
            matched_edges = jnp.zeros(n_assignments, dtype=jnp.int32)
        else:
            adj = jnp.asarray(
                _edges_to_adj_matrix(
                    instance.n_vars, instance.edges, directed=instance.directed
                )
            )
            step_ok = (
                adj[arr, jnp.roll(arr, -1, axis=1)]
                if instance.cycle
                else adj[arr[:, :-1], arr[:, 1:]]
            )
            matched_edges = jnp.sum(step_ok, axis=-1, dtype=jnp.int32)
        edge_violations = jnp.int32(n_edge_constraints) - matched_edges

        n_endpoint_constraints = int(instance.start is not None) + int(
            instance.end is not None
        )
        matched_endpoints = jnp.zeros(n_assignments, dtype=jnp.int32)
        if instance.start is not None:
            matched_endpoints = matched_endpoints + (
                arr[:, 0] == instance.start
            ).astype(jnp.int32)
        if instance.end is not None:
            matched_endpoints = matched_endpoints + (arr[:, -1] == instance.end).astype(
                jnp.int32
            )
        endpoint_violations = jnp.int32(n_endpoint_constraints) - matched_endpoints

        is_solved = (
            (collisions == 0) & (edge_violations == 0) & (endpoint_violations == 0)
        )
        total_constraints = float(n_pairs + n_edge_constraints + n_endpoint_constraints)
        score = (injective_pairs + matched_edges + matched_endpoints).astype(
            jnp.float32
        ) / total_constraints

        return BatchEvaluation(
            is_solved=is_solved,
            score=score,
            extra={
                "collisions": collisions,
                "edge_violations": edge_violations,
                "endpoint_violations": endpoint_violations,
            },
        )


def _sample_random_edges(
    n_vars: int, edge_prob: float, rng: np.random.Generator, *, directed: bool
) -> np.ndarray:
    if directed:
        u_all, v_all = np.where(~np.eye(n_vars, dtype=np.bool_))
    else:
        u_all, v_all = np.triu_indices(n_vars, k=1)
    keep = rng.random(u_all.shape[0]) < edge_prob
    return np.column_stack([u_all[keep], v_all[keep]]).astype(np.int32)


def generate_random_hamiltonian_path_instance(
    n_vars: int,
    rng: np.random.Generator,
    instance_id: str,
    *,
    edge_prob: float = DEFAULT_HAMILTONIAN_PATH_EDGE_PROB,
    directed: bool = True,
    cycle: bool = False,
    pin_endpoints: bool | None = None,
    planted: bool = False,
) -> HamiltonianPathInstance:
    """Generate a random Hamiltonian Path / Cycle instance (Adleman defaults)."""
    directed_flag = _validate_bool_flag(directed, name="directed")
    cycle_flag = _validate_bool_flag(cycle, name="cycle")
    pin_flag = _resolve_pin_endpoints(pin_endpoints, cycle=cycle_flag)
    planted_flag = _validate_bool_flag(planted, name="planted")
    min_vars = 3 if (cycle_flag and not directed_flag) else 2
    n_vars_int = _validate_int_ge(n_vars, min_value=min_vars, name="n_vars")
    p = _validate_edge_prob(edge_prob)

    edges = _sample_random_edges(n_vars_int, p, rng, directed=directed_flag)
    start: int | None = None
    end: int | None = None

    if planted_flag:
        perm = rng.permutation(n_vars_int)
        if pin_flag:
            start = int(perm[0])
            end = int(perm[-1])
        adj = _edges_to_adj_matrix(n_vars_int, edges, directed=directed_flag)
        u_p = perm if cycle_flag else perm[:-1]
        v_p = np.roll(perm, -1) if cycle_flag else perm[1:]
        adj[u_p, v_p] = True
        if not directed_flag:
            adj[v_p, u_p] = True
        u_e, v_e = np.where(adj) if directed_flag else np.where(np.triu(adj, k=1))
        edges = np.column_stack([u_e, v_e]).astype(np.int32)
    elif pin_flag:
        endpoints = rng.choice(n_vars_int, size=2, replace=False)
        start = int(endpoints[0])
        end = int(endpoints[1])

    return HamiltonianPathInstance(
        instance_id=instance_id,
        n_vars=n_vars_int,
        edges=edges,
        directed=directed_flag,
        cycle=cycle_flag,
        start=start,
        end=end,
    )


def generate_random_hamiltonian_path_suite(
    n_vars: int = DEFAULT_HAMILTONIAN_PATH_N_VARS,
    edge_prob: float = DEFAULT_HAMILTONIAN_PATH_EDGE_PROB,
    n_instances: int = 10,
    seed: int = 0,
    *,
    directed: bool = True,
    cycle: bool = False,
    pin_endpoints: bool | None = None,
    planted: bool = False,
    name: str | None = None,
) -> BenchmarkSuite[HamiltonianPathInstance]:
    """Generate a deterministic BenchmarkSuite of random Hamiltonian Path / Cycle instances."""
    directed_flag = _validate_bool_flag(directed, name="directed")
    cycle_flag = _validate_bool_flag(cycle, name="cycle")
    pin_flag = _resolve_pin_endpoints(pin_endpoints, cycle=cycle_flag)
    planted_flag = _validate_bool_flag(planted, name="planted")
    min_vars = 3 if (cycle_flag and not directed_flag) else 2
    n_vars_int = _validate_int_ge(n_vars, min_value=min_vars, name="n_vars")
    p = _validate_edge_prob(edge_prob)
    n_instances_int = _validate_n_instances(n_instances)
    seed_int = _validate_seed(seed)

    rng = np.random.default_rng(seed_int)
    instances = tuple(
        generate_random_hamiltonian_path_instance(
            n_vars=n_vars_int,
            rng=rng,
            instance_id=f"hampath_{idx:04d}",
            edge_prob=p,
            directed=directed_flag,
            cycle=cycle_flag,
            pin_endpoints=pin_flag,
            planted=planted_flag,
        )
        for idx in range(n_instances_int)
    )
    dir_tag = "directed" if directed_flag else "undirected"
    kind_tag = "cycle" if cycle_flag else ("stpath" if pin_flag else "path")
    planted_tag = "planted" if planted_flag else "unplanted"
    suite_name = (
        name
        if name is not None
        else f"random_ham_{dir_tag}_{kind_tag}_n{n_vars_int}_p{p:g}_{planted_tag}"
    )
    return BenchmarkSuite(
        name=suite_name,
        problem_name=HamiltonianPathProblem.name,
        instances=instances,
        metadata={
            "n_vars": n_vars_int,
            "edge_prob": p,
            "n_instances": n_instances_int,
            "seed": seed_int,
            "directed": directed_flag,
            "cycle": cycle_flag,
            "pin_endpoints": pin_flag,
            "planted": planted_flag,
        },
    )


__all__ = [
    "HamiltonianPathInstance",
    "HamiltonianPathProblem",
    "generate_random_hamiltonian_path_instance",
    "generate_random_hamiltonian_path_suite",
]
