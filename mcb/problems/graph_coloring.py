"""Graph k-Coloring problem definition, readout validation, and suite generation."""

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


@dataclass(frozen=True)
class GraphColoringInstance(ProblemInstance):
    """Immutable undirected Graph k-Coloring problem instance."""

    instance_id: str
    n_vars: int
    n_colors: int
    edges: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "instance_id", _validate_instance_id(self.instance_id))
        n_vars = _validate_int_ge(self.n_vars, min_value=2, name="n_vars")
        n_colors = _validate_int_ge(self.n_colors, min_value=2, name="n_colors")
        edges_arr = _validate_undirected_edges(self.edges, n_vars)
        object.__setattr__(self, "n_vars", n_vars)
        object.__setattr__(self, "n_colors", n_colors)
        object.__setattr__(self, "edges", edges_arr)

    @property
    def n_edges(self) -> int:
        """Number of undirected edges in the graph."""
        return int(self.edges.shape[0])

    @property
    def avg_degree(self) -> float:
        """Average vertex degree (``2 * n_edges / n_vars``)."""
        return float(2.0 * self.n_edges / self.n_vars)

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing this Graph Coloring instance."""
        return {
            "instance_id": self.instance_id,
            "n_vars": self.n_vars,
            "n_colors": self.n_colors,
            "n_edges": self.n_edges,
            "avg_degree": self.avg_degree,
        }


class GraphColoringProblem(Problem[GraphColoringInstance, jax.Array, OneHotReadout]):
    """Graph k-Coloring benchmark problem implementing readout validation and evaluation."""

    name: str = "graph_coloring"

    def validate_readout(
        self,
        readout: Any,
        network: stx.ReactionNetwork,
        instance: GraphColoringInstance,
    ) -> None:
        """Verify ``readout`` is a valid OneHotReadout matching ``network`` and ``instance``."""
        validate_one_hot_readout(
            readout,
            network,
            instance.n_vars,
            instance.n_colors,
        )

    def evaluate_batch(
        self,
        instance: GraphColoringInstance,
        assignments: jax.Array | np.ndarray | Any,
    ) -> BatchEvaluation:
        """Evaluate a batch of integer color assignments of shape ``(n_assignments, n_vars)``."""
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
                f"assignments has {raw.shape[1]} variables, expected {instance.n_vars}"
            )

        arr = raw.astype(jnp.int32)
        n_assignments = arr.shape[0]
        if (
            not isinstance(arr, jax.core.Tracer)
            and n_assignments > 0
            and (bool(jnp.any(arr < 0)) or bool(jnp.any(arr >= instance.n_colors)))
        ):
            raise ValueError(
                f"All color assignments must satisfy 0 <= c < {instance.n_colors}"
            )

        n_edges = instance.n_edges
        if n_assignments == 0:
            return BatchEvaluation(
                is_solved=jnp.empty(0, dtype=jnp.bool_),
                score=jnp.empty(0, dtype=jnp.float32),
                extra={
                    "proper_edges": jnp.empty(0, dtype=jnp.int32),
                    "conflicts": jnp.empty(0, dtype=jnp.int32),
                },
            )

        if n_edges == 0:
            return BatchEvaluation(
                is_solved=jnp.ones(n_assignments, dtype=jnp.bool_),
                score=jnp.ones(n_assignments, dtype=jnp.float32),
                extra={
                    "proper_edges": jnp.zeros(n_assignments, dtype=jnp.int32),
                    "conflicts": jnp.zeros(n_assignments, dtype=jnp.int32),
                },
            )

        edges = jnp.asarray(instance.edges, dtype=jnp.int32)
        proper = arr[:, edges[:, 0]] != arr[:, edges[:, 1]]
        proper_edges = jnp.sum(proper, axis=-1, dtype=jnp.int32)
        conflicts = jnp.int32(n_edges) - proper_edges
        is_solved = proper_edges == n_edges
        score = proper_edges.astype(jnp.float32) / float(n_edges)

        return BatchEvaluation(
            is_solved=is_solved,
            score=score,
            extra={
                "proper_edges": proper_edges,
                "conflicts": conflicts,
            },
        )


def generate_random_graph_coloring_instance(
    n_vars: int,
    n_colors: int,
    edge_prob: float,
    rng: np.random.Generator,
    instance_id: str,
    *,
    planted: bool = True,
) -> GraphColoringInstance:
    """Generate a random Graph k-Coloring instance (optionally planted)."""
    n_vars_int = _validate_int_ge(n_vars, min_value=2, name="n_vars")
    n_colors_int = _validate_int_ge(n_colors, min_value=2, name="n_colors")
    p = _validate_edge_prob(edge_prob)
    if not isinstance(planted, bool):
        raise TypeError(f"planted must be a bool, got {type(planted).__name__}")

    u_all, v_all = np.triu_indices(n_vars_int, k=1)
    if planted:
        colors = rng.integers(0, n_colors_int, size=n_vars_int, dtype=np.int32)
        if np.all(colors == colors[0]):
            colors[-1] = (colors[-1] + 1) % n_colors_int
        diff_mask = colors[u_all] != colors[v_all]
        u_cand = u_all[diff_mask]
        v_cand = v_all[diff_mask]
    else:
        u_cand = u_all
        v_cand = v_all

    keep = rng.random(u_cand.shape[0]) < p
    edges = np.column_stack([u_cand[keep], v_cand[keep]]).astype(np.int32)

    return GraphColoringInstance(
        instance_id=instance_id,
        n_vars=n_vars_int,
        n_colors=n_colors_int,
        edges=edges,
    )


def generate_random_graph_coloring_suite(
    n_vars: int,
    n_colors: int = 3,
    edge_prob: float = 0.5,
    n_instances: int = 10,
    seed: int = 0,
    *,
    planted: bool = True,
    name: str | None = None,
) -> BenchmarkSuite[GraphColoringInstance]:
    """Generate a deterministic BenchmarkSuite of random Graph k-Coloring instances."""
    n_vars_int = _validate_int_ge(n_vars, min_value=2, name="n_vars")
    n_instances_int = _validate_n_instances(n_instances)
    n_colors_int = _validate_int_ge(n_colors, min_value=2, name="n_colors")
    p = _validate_edge_prob(edge_prob)
    seed_int = _validate_seed(seed)
    if not isinstance(planted, bool):
        raise TypeError(f"planted must be a bool, got {type(planted).__name__}")

    rng = np.random.default_rng(seed_int)
    instances = tuple(
        generate_random_graph_coloring_instance(
            n_vars=n_vars_int,
            n_colors=n_colors_int,
            edge_prob=p,
            rng=rng,
            instance_id=f"gcol_{idx:04d}",
            planted=planted,
        )
        for idx in range(n_instances_int)
    )
    suffix = "planted" if planted else "unplanted"
    suite_name = (
        name
        if name is not None
        else f"random_{n_colors_int}col_n{n_vars_int}_p{p:g}_{suffix}"
    )
    return BenchmarkSuite(
        name=suite_name,
        problem_name=GraphColoringProblem.name,
        instances=instances,
        metadata={
            "n_vars": n_vars_int,
            "n_colors": n_colors_int,
            "edge_prob": p,
            "n_instances": n_instances_int,
            "seed": seed_int,
            "planted": planted,
        },
    )


__all__ = [
    "GraphColoringInstance",
    "GraphColoringProblem",
    "generate_random_graph_coloring_instance",
    "generate_random_graph_coloring_suite",
]
