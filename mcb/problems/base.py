"""Abstract problem, instance, readout, and suite contracts."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import stochastix as stx

from mcb.types import BatchEvaluation


class ProblemInstance(ABC):
    """Abstract base class for an individual benchmark problem instance.

    Subclasses must define a non-empty ``instance_id: str`` attribute and
    implement :meth:`to_metadata`.
    """

    instance_id: str

    @abstractmethod
    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing this instance.

        All values must be strictly JSON-serializable with ``allow_nan=False``
        (no ``NaN`` or ``Inf`` floats).
        """


class ReadoutSpec(ABC):
    """Abstract base class describing how to read out variables from CRN species."""

    @abstractmethod
    def species_names(self) -> tuple[str, ...]:
        """Return all species names referenced by this readout."""


class BinaryPairReadout(ReadoutSpec):
    """Abstract readout exposing paired ``(true, false)`` species trajectories."""

    @abstractmethod
    def extract(self, results: stx.SimulationResults) -> tuple[jax.Array, jax.Array]:
        """Return ``(x_true, x_false)`` arrays of shape ``(..., n_timepoints, n_vars)``.

        Must work both on endpoint-only simulation results (``save_trajectory=False``,
        where ``n_timepoints == 2``) and on full or single-timepoint trajectory results.
        """


@dataclass(frozen=True)
class DualRailReadout(BinaryPairReadout):
    """Dual-rail readout mapping each binary variable to ``(true_species, false_species)``."""

    var_species: tuple[tuple[str, str], ...]

    def species_names(self) -> tuple[str, ...]:
        """Return flattened tuple of all ``2 * n_vars`` readout species names."""
        return tuple(name for pair in self.var_species for name in pair)

    def extract(self, results: stx.SimulationResults) -> tuple[jax.Array, jax.Array]:
        """Extract ``(x_true, x_false)`` trajectory arrays of shape ``(..., n_t, n_vars)``."""
        if results.species is None:
            raise ValueError("results.species must not be None to extract readout")

        species_index = {name: i for i, name in enumerate(results.species)}
        try:
            true_idx = jnp.array(
                [species_index[t_name] for t_name, _ in self.var_species],
                dtype=jnp.int32,
            )
            false_idx = jnp.array(
                [species_index[f_name] for _, f_name in self.var_species],
                dtype=jnp.int32,
            )
        except KeyError as exc:
            raise ValueError(
                f"Readout species {exc.args[0]!r} not found in simulation results"
            ) from exc

        x = jnp.asarray(results.x)
        return x[..., true_idx], x[..., false_idx]


class CategoricalReadout(ReadoutSpec):
    """Abstract readout exposing multi-class species trajectories."""

    @abstractmethod
    def extract(self, results: stx.SimulationResults) -> jax.Array:
        """Return species counts of shape ``(..., n_timepoints, n_vars, n_classes)``.

        Must work both on endpoint-only simulation results (``save_trajectory=False``,
        where ``n_timepoints == 2``) and on full or single-timepoint trajectory results.
        """


@dataclass(frozen=True)
class OneHotReadout(CategoricalReadout):
    """One-hot readout mapping each variable to a tuple of ``k`` class species names."""

    var_species: tuple[tuple[str, ...], ...]

    def species_names(self) -> tuple[str, ...]:
        """Return flattened tuple of all ``n_vars * k`` readout species names."""
        return tuple(name for group in self.var_species for name in group)

    def extract(self, results: stx.SimulationResults) -> jax.Array:
        """Extract trajectory array of shape ``(..., n_t, n_vars, n_classes)``."""
        if results.species is None:
            raise ValueError("results.species must not be None to extract readout")
        if len(self.var_species) < 1:
            raise ValueError(
                "OneHotReadout.var_species must contain at least 1 variable"
            )
        n_classes = len(self.var_species[0])
        if n_classes < 1 or any(len(group) != n_classes for group in self.var_species):
            raise ValueError(
                "OneHotReadout.var_species groups must be non-empty and have uniform length"
            )

        species_index = {name: i for i, name in enumerate(results.species)}
        try:
            idx = jnp.array(
                [[species_index[name] for name in group] for group in self.var_species],
                dtype=jnp.int32,
            )
        except KeyError as exc:
            raise ValueError(
                f"Readout species {exc.args[0]!r} not found in simulation results"
            ) from exc

        x = jnp.asarray(results.x)
        return x[..., idx]


def _validate_species_groups(
    readout: DualRailReadout | OneHotReadout,
    network: stx.ReactionNetwork,
    n_vars: int,
    n_classes: int,
    *,
    group_label: str,
) -> None:
    """Validate grouped variable species names against ``network`` and dimensions."""
    groups: Sequence[Any] = readout.var_species
    if len(groups) != n_vars:
        raise ValueError(
            f"{type(readout).__name__} has {len(groups)} {group_label}, "
            f"expected {n_vars}"
        )

    network_species = set(network.species)
    seen: set[str] = set()
    for var_idx, group in enumerate(groups):
        if not isinstance(group, (tuple, list)) or len(group) != n_classes:
            raise ValueError(
                f"Readout entry for variable {var_idx} must have length {n_classes}, "
                f"got {group!r}"
            )
        for species_name in group:
            if not isinstance(species_name, str):
                raise ValueError(  # noqa: TRY004
                    f"Readout species names for variable {var_idx} must be strings, "
                    f"got {type(species_name).__name__}"
                )
            if species_name not in network_species:
                raise ValueError(
                    f"Readout species {species_name!r} (variable {var_idx}) "
                    "is not in network.species"
                )
            if species_name in seen:
                raise ValueError(
                    f"Duplicate readout species {species_name!r}: all "
                    f"{n_vars * n_classes} species must be distinct"
                )
            seen.add(species_name)


def validate_dual_rail_readout(
    readout: Any,
    network: stx.ReactionNetwork,
    n_vars: int,
    *,
    expected_name: str = "DualRailReadout",
) -> None:
    """Verify ``readout`` is a valid :class:`DualRailReadout` matching ``network`` and ``n_vars``."""
    if not isinstance(readout, DualRailReadout):
        raise ValueError(  # noqa: TRY004
            f"Expected {expected_name}, got {type(readout).__name__}"
        )
    _validate_species_groups(
        readout,
        network,
        n_vars,
        2,
        group_label="variable pairs",
    )


def validate_one_hot_readout(
    readout: Any,
    network: stx.ReactionNetwork,
    n_vars: int,
    n_classes: int,
    *,
    expected_name: str = "OneHotReadout",
) -> None:
    """Verify ``readout`` is a valid :class:`OneHotReadout` matching ``network``, ``n_vars``, and ``n_classes``."""
    if not isinstance(readout, OneHotReadout):
        raise ValueError(  # noqa: TRY004
            f"Expected {expected_name}, got {type(readout).__name__}"
        )
    _validate_species_groups(
        readout,
        network,
        n_vars,
        n_classes,
        group_label="variable groups",
    )


class Problem[InstanceT, SolutionT, ReadoutSpecT](ABC):
    """Abstract base class for an NP-hard benchmark problem family.

    Subclasses must define a non-empty ``name: str`` attribute and implement
    :meth:`validate_readout` and :meth:`evaluate_batch`.
    """

    name: str

    @abstractmethod
    def validate_readout(
        self,
        readout: ReadoutSpecT,
        network: stx.ReactionNetwork,
        instance: InstanceT,
    ) -> None:
        """Validate that ``readout`` matches ``network`` species and ``instance``.

        Should raise ``ValidationError`` or ``ValueError`` / ``TypeError`` if invalid.
        """

    @abstractmethod
    def evaluate_batch(
        self,
        instance: InstanceT,
        assignments: SolutionT,
    ) -> BatchEvaluation:
        """Evaluate a batch of candidate assignments against ``instance``.

        Must return a :class:`mcb.types.BatchEvaluation` where:
        - ``is_solved`` is a 1D boolean array of shape ``(n_assignments,)``.
        - ``score`` is a 1D finite floating array of shape ``(n_assignments,)``.
        - Empty batches (``n_assignments == 0``) return length-0 arrays with valid dtypes.
        - ``extra`` maps metric names to 1D arrays of shape ``(n_assignments,)`` (optional).
        """


@dataclass(frozen=True)
class BenchmarkSuite[InstanceT]:
    """Immutable collection of problem instances for benchmarking."""

    name: str
    problem_name: str
    instances: tuple[InstanceT, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_instance_id(instance_id: Any) -> str:
    """Validate that ``instance_id`` is a non-empty string."""
    if not isinstance(instance_id, str) or not instance_id.strip():
        raise ValueError(f"instance_id must be a non-empty string, got {instance_id!r}")
    return instance_id


def _validate_int_ge(value: Any, *, min_value: int, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer ``>= min_value``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be an integer >= {min_value}, got {type(value).__name__}"
        )
    val = int(value)
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


def _validate_positive_float(value: Any, *, name: str) -> float:
    """Validate that ``value`` is a finite real number ``> 0.0``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not (math.isfinite(float(value)) and float(value) > 0.0)
    ):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


def _validate_edge_prob(edge_prob: Any, *, name: str = "edge_prob") -> float:
    """Validate that ``edge_prob`` is a finite probability in ``[0.0, 1.0]``."""
    if isinstance(edge_prob, bool) or not isinstance(
        edge_prob, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {type(edge_prob).__name__}")
    val = float(edge_prob)
    if not (math.isfinite(val) and 0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {edge_prob!r}")
    return val


def _validate_non_negative_float(value: Any, *, name: str) -> float:
    """Validate that ``value`` is a finite real number ``>= 0.0``."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    val = float(value)
    if not (math.isfinite(val) and val >= 0.0):
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return val


def _validate_n_instances(n_instances: Any) -> int:
    """Validate that ``n_instances`` is an integer ``>= 1``."""
    return _validate_int_ge(n_instances, min_value=1, name="n_instances")


def _validate_seed(seed: Any) -> int:
    """Validate that ``seed`` is a non-boolean integer."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    return int(seed)


def _validate_bool_flag(value: Any, *, name: str) -> bool:
    """Validate that ``value`` is a Python ``bool``."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _edges_to_adj_matrix(
    n_nodes: int, edges: np.ndarray, *, directed: bool = False
) -> np.ndarray:
    """Convert an ``(n_edges, 2)`` edge list into a boolean adjacency matrix."""
    adj = np.zeros((n_nodes, n_nodes), dtype=np.bool_)
    if edges.shape[0] > 0:
        u = edges[:, 0]
        v = edges[:, 1]
        adj[u, v] = True
        if not directed:
            adj[v, u] = True
    return adj


def _validate_graph_edges(edges: Any, n_vars: int, *, directed: bool) -> np.ndarray:
    """Validate and canonicalize a graph edge list to read-only ``int32``.

    Each edge ``(u, v)`` is validated in ``int64`` to satisfy ``0 <= u, v < n_vars``
    and ``u != v``, checked for duplicates, and (when ``directed=False``) sorted to
    ``(min(u, v), max(u, v))``.
    """
    raw = np.asarray(edges)
    if raw.ndim != 2 or raw.shape[1] != 2:
        raise ValueError(f"edges must have shape (n_edges, 2), got {raw.shape}")
    if raw.shape[0] > 0:
        if not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"edges must have an integer dtype, got {raw.dtype}")
        raw_i64 = raw.astype(np.int64, copy=False)
        if np.any((raw_i64 < 0) | (raw_i64 >= n_vars)):
            raise ValueError(f"All edge endpoints must satisfy 0 <= v < {n_vars}")
        if np.any(raw_i64[:, 0] == raw_i64[:, 1]):
            raise ValueError("Graph edges cannot contain self-loops")
        arr = (
            raw_i64.astype(np.int32, copy=True)
            if directed
            else np.sort(raw_i64, axis=1).astype(np.int32, copy=True)
        )
        if np.unique(arr, axis=0).shape[0] != arr.shape[0]:
            raise ValueError("Graph edges must not contain duplicate edges")
    else:
        arr = np.empty((0, 2), dtype=np.int32)
    arr.flags.writeable = False
    return arr


def _validate_undirected_edges(edges: Any, n_vars: int) -> np.ndarray:
    """Validate and canonicalize an undirected graph edge list to read-only ``int32``."""
    return _validate_graph_edges(edges, n_vars, directed=False)


def _validate_directed_edges(edges: Any, n_vars: int) -> np.ndarray:
    """Validate a directed graph edge list to read-only ``int32``."""
    return _validate_graph_edges(edges, n_vars, directed=True)


__all__ = [
    "BenchmarkSuite",
    "BinaryPairReadout",
    "CategoricalReadout",
    "DualRailReadout",
    "OneHotReadout",
    "Problem",
    "ProblemInstance",
    "ReadoutSpec",
    "validate_dual_rail_readout",
    "validate_one_hot_readout",
]
