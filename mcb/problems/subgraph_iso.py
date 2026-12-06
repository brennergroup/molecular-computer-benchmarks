"""Subgraph Isomorphism problem definition, readout validation, and suite generation."""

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
    _validate_edge_prob,
    _validate_instance_id,
    _validate_int_ge,
    _validate_n_instances,
    _validate_seed,
    _validate_undirected_edges,
    validate_one_hot_readout,
)

DEFAULT_SUBGRAPH_ISO_PATTERN_EDGE_PROB: float = 0.5
DEFAULT_SUBGRAPH_ISO_TARGET_EDGE_PROB: float = 0.5


def _validate_bool_flag(value: Any, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _validate_graph_sizes(n_pattern: Any, n_target: Any) -> tuple[int, int]:
    k = _validate_int_ge(n_pattern, min_value=2, name="n_pattern")
    n = _validate_int_ge(n_target, min_value=2, name="n_target")
    if n < k:
        raise ValueError(f"n_target ({n}) must be >= n_pattern ({k})")
    return k, n


@dataclass(frozen=True)
class SubgraphIsoInstance(ProblemInstance):
    """Immutable undirected Subgraph Isomorphism problem instance.

    Represents a pattern graph ``H`` on ``0..n_pattern-1`` and a target graph ``G``
    on ``0..n_target-1``. A candidate assignment is a mapping ``f: V(H) -> V(G)``
    of length ``n_pattern`` with entries in ``0..n_target-1``.
    """

    instance_id: str
    n_pattern: int
    n_target: int
    pattern_edges: np.ndarray
    target_edges: np.ndarray
    induced: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "instance_id", _validate_instance_id(self.instance_id))
        n_pattern, n_target = _validate_graph_sizes(self.n_pattern, self.n_target)
        pattern_edges = _validate_undirected_edges(self.pattern_edges, n_pattern)
        target_edges = _validate_undirected_edges(self.target_edges, n_target)
        induced = _validate_bool_flag(self.induced, name="induced")
        object.__setattr__(self, "n_pattern", n_pattern)
        object.__setattr__(self, "n_target", n_target)
        object.__setattr__(self, "pattern_edges", pattern_edges)
        object.__setattr__(self, "target_edges", target_edges)
        object.__setattr__(self, "induced", induced)

    @property
    def n_pattern_edges(self) -> int:
        """Number of undirected edges in the pattern graph."""
        return int(self.pattern_edges.shape[0])

    @property
    def n_target_edges(self) -> int:
        """Number of undirected edges in the target graph."""
        return int(self.target_edges.shape[0])

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing this Subgraph Iso instance."""
        return {
            "instance_id": self.instance_id,
            "n_pattern": self.n_pattern,
            "n_target": self.n_target,
            "n_pattern_edges": self.n_pattern_edges,
            "n_target_edges": self.n_target_edges,
            "induced": self.induced,
        }


def _edges_to_adj_matrix(n_nodes: int, edges: np.ndarray) -> np.ndarray:
    adj = np.zeros((n_nodes, n_nodes), dtype=np.bool_)
    if edges.shape[0] > 0:
        u = edges[:, 0]
        v = edges[:, 1]
        adj[u, v] = True
        adj[v, u] = True
    return adj


class SubgraphIsoProblem(Problem[SubgraphIsoInstance, jax.Array, OneHotReadout]):
    """Subgraph Isomorphism benchmark problem (non-induced and induced)."""

    name: str = "subgraph_iso"

    def validate_readout(
        self,
        readout: Any,
        network: stx.ReactionNetwork,
        instance: SubgraphIsoInstance,
    ) -> None:
        """Verify ``readout`` is a valid OneHotReadout matching ``network`` and ``instance``."""
        validate_one_hot_readout(
            readout,
            network,
            instance.n_pattern,
            instance.n_target,
        )

    def evaluate_batch(
        self,
        instance: SubgraphIsoInstance,
        assignments: jax.Array | np.ndarray | Any,
    ) -> BatchEvaluation:
        """Evaluate a batch of vertex mappings of shape ``(n_assignments, n_pattern)``."""
        raw = jnp.asarray(assignments)
        if not jnp.issubdtype(raw.dtype, jnp.integer):
            raise ValueError(
                f"assignments must have an integer dtype (not bool/float), got {raw.dtype}"
            )
        if raw.ndim != 2:
            raise ValueError(
                f"assignments must be 2D with shape (n_assignments, n_pattern), "
                f"got shape {raw.shape}"
            )
        if raw.shape[1] != instance.n_pattern:
            raise ValueError(
                f"assignments has {raw.shape[1]} pattern vertices, "
                f"expected {instance.n_pattern}"
            )

        n_assignments = raw.shape[0]
        if (
            not isinstance(raw, jax.core.Tracer)
            and n_assignments > 0
            and (bool(jnp.any(raw < 0)) or bool(jnp.any(raw >= instance.n_target)))
        ):
            raise ValueError(
                f"All vertex assignments must satisfy 0 <= v < {instance.n_target}"
            )
        arr = raw.astype(jnp.int32)

        if n_assignments == 0:
            return BatchEvaluation(
                is_solved=jnp.empty(0, dtype=jnp.bool_),
                score=jnp.empty(0, dtype=jnp.float32),
                extra={
                    "collisions": jnp.empty(0, dtype=jnp.int32),
                    "edge_violations": jnp.empty(0, dtype=jnp.int32),
                },
            )

        pair_u, pair_v = np.triu_indices(instance.n_pattern, k=1)
        n_pairs = int(pair_u.shape[0])
        pair_u_j = jnp.asarray(pair_u, dtype=jnp.int32)
        pair_v_j = jnp.asarray(pair_v, dtype=jnp.int32)

        mapped_u = arr[:, pair_u_j]
        mapped_v = arr[:, pair_v_j]
        pair_distinct = mapped_u != mapped_v
        injective_pairs = jnp.sum(pair_distinct, axis=-1, dtype=jnp.int32)
        collisions = jnp.int32(n_pairs) - injective_pairs

        if instance.induced:
            adj_target = jnp.asarray(
                _edges_to_adj_matrix(instance.n_target, instance.target_edges)
            )
            adj_pattern = _edges_to_adj_matrix(
                instance.n_pattern, instance.pattern_edges
            )
            pattern_pair_adj = jnp.asarray(adj_pattern[pair_u, pair_v])
            mapped_adj = adj_target[mapped_u, mapped_v]
            edge_ok = pair_distinct & (mapped_adj == pattern_pair_adj[None, :])
            matched_constraints = jnp.sum(edge_ok, axis=-1, dtype=jnp.int32)
            n_edge_constraints = n_pairs
        else:
            n_edge_constraints = instance.n_pattern_edges
            if n_edge_constraints == 0:
                matched_constraints = jnp.zeros(n_assignments, dtype=jnp.int32)
            else:
                adj_target = jnp.asarray(
                    _edges_to_adj_matrix(instance.n_target, instance.target_edges)
                )
                p_edges = jnp.asarray(instance.pattern_edges, dtype=jnp.int32)
                edge_ok = adj_target[arr[:, p_edges[:, 0]], arr[:, p_edges[:, 1]]]
                matched_constraints = jnp.sum(edge_ok, axis=-1, dtype=jnp.int32)

        edge_violations = jnp.int32(n_edge_constraints) - matched_constraints
        is_solved = (collisions == 0) & (edge_violations == 0)
        total_constraints = float(n_pairs + n_edge_constraints)
        score = (injective_pairs + matched_constraints).astype(
            jnp.float32
        ) / total_constraints

        return BatchEvaluation(
            is_solved=is_solved,
            score=score,
            extra={
                "collisions": collisions,
                "edge_violations": edge_violations,
            },
        )


def _sample_er_edges(
    n_nodes: int, edge_prob: float, rng: np.random.Generator
) -> np.ndarray:
    u_all, v_all = np.triu_indices(n_nodes, k=1)
    keep = rng.random(u_all.shape[0]) < edge_prob
    return np.column_stack([u_all[keep], v_all[keep]]).astype(np.int32)


def generate_random_subgraph_iso_instance(
    n_pattern: int,
    n_target: int,
    rng: np.random.Generator,
    instance_id: str,
    *,
    pattern_edge_prob: float = DEFAULT_SUBGRAPH_ISO_PATTERN_EDGE_PROB,
    target_edge_prob: float = DEFAULT_SUBGRAPH_ISO_TARGET_EDGE_PROB,
    induced: bool = False,
    planted: bool = False,
) -> SubgraphIsoInstance:
    """Generate a random Subgraph Isomorphism instance (optionally induced/planted)."""
    k, n = _validate_graph_sizes(n_pattern, n_target)
    p_h = _validate_edge_prob(pattern_edge_prob, name="pattern_edge_prob")
    p_g = _validate_edge_prob(target_edge_prob, name="target_edge_prob")
    induced_flag = _validate_bool_flag(induced, name="induced")
    planted_flag = _validate_bool_flag(planted, name="planted")

    pattern_edges = _sample_er_edges(k, p_h, rng)
    target_edges = _sample_er_edges(n, p_g, rng)

    if planted_flag:
        embedding = rng.choice(n, size=k, replace=False)
        if induced_flag or pattern_edges.shape[0] > 0:
            adj_g = _edges_to_adj_matrix(n, target_edges)
            if induced_flag:
                adj_g[np.ix_(embedding, embedding)] = _edges_to_adj_matrix(
                    k, pattern_edges
                )
            else:
                tu = embedding[pattern_edges[:, 0]]
                tv = embedding[pattern_edges[:, 1]]
                adj_g[tu, tv] = True
                adj_g[tv, tu] = True
            u_t, v_t = np.where(np.triu(adj_g, k=1))
            target_edges = np.column_stack([u_t, v_t]).astype(np.int32)

    return SubgraphIsoInstance(
        instance_id=instance_id,
        n_pattern=k,
        n_target=n,
        pattern_edges=pattern_edges,
        target_edges=target_edges,
        induced=induced_flag,
    )


def generate_random_subgraph_iso_suite(
    n_pattern: int = 4,
    n_target: int = 8,
    pattern_edge_prob: float = DEFAULT_SUBGRAPH_ISO_PATTERN_EDGE_PROB,
    target_edge_prob: float = DEFAULT_SUBGRAPH_ISO_TARGET_EDGE_PROB,
    n_instances: int = 10,
    seed: int = 0,
    *,
    induced: bool = False,
    planted: bool = False,
    name: str | None = None,
) -> BenchmarkSuite[SubgraphIsoInstance]:
    """Generate a deterministic BenchmarkSuite of random Subgraph Isomorphism instances."""
    k, n = _validate_graph_sizes(n_pattern, n_target)
    p_h = _validate_edge_prob(pattern_edge_prob, name="pattern_edge_prob")
    p_g = _validate_edge_prob(target_edge_prob, name="target_edge_prob")
    n_instances_int = _validate_n_instances(n_instances)
    seed_int = _validate_seed(seed)
    induced_flag = _validate_bool_flag(induced, name="induced")
    planted_flag = _validate_bool_flag(planted, name="planted")

    rng = np.random.default_rng(seed_int)
    instances = tuple(
        generate_random_subgraph_iso_instance(
            n_pattern=k,
            n_target=n,
            rng=rng,
            instance_id=f"subiso_{idx:04d}",
            pattern_edge_prob=p_h,
            target_edge_prob=p_g,
            induced=induced_flag,
            planted=planted_flag,
        )
        for idx in range(n_instances_int)
    )
    mode_tag = "induced" if induced_flag else "noninduced"
    planted_tag = "planted" if planted_flag else "unplanted"
    suite_name = (
        name
        if name is not None
        else (f"random_subiso_{mode_tag}_k{k}_n{n}_ph{p_h:g}_pg{p_g:g}_{planted_tag}")
    )
    return BenchmarkSuite(
        name=suite_name,
        problem_name=SubgraphIsoProblem.name,
        instances=instances,
        metadata={
            "n_pattern": k,
            "n_target": n,
            "pattern_edge_prob": p_h,
            "target_edge_prob": p_g,
            "n_instances": n_instances_int,
            "seed": seed_int,
            "induced": induced_flag,
            "planted": planted_flag,
        },
    )


__all__ = [
    "SubgraphIsoInstance",
    "SubgraphIsoProblem",
    "generate_random_subgraph_iso_instance",
    "generate_random_subgraph_iso_suite",
]
