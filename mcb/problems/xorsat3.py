"""Random 3-XORSAT problem definition, readout validation, and suite generation."""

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
    DualRailReadout,
    Problem,
    ProblemInstance,
    _validate_instance_id,
    _validate_int_ge,
    _validate_n_instances,
    _validate_positive_float,
    _validate_seed,
    validate_dual_rail_readout,
)


@dataclass(frozen=True)
class XORSAT3Instance(ProblemInstance):
    """Immutable 3-XORSAT instance with 0-based variable indices and binary RHS."""

    instance_id: str
    n_vars: int
    clauses: np.ndarray
    rhs: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "instance_id", _validate_instance_id(self.instance_id))
        n_vars = _validate_int_ge(self.n_vars, min_value=3, name="n_vars")
        object.__setattr__(self, "n_vars", n_vars)

        raw_clauses = np.asarray(self.clauses)
        if raw_clauses.ndim != 2 or raw_clauses.shape[1] != 3:
            raise ValueError(
                f"clauses must have shape (n_clauses, 3), got {raw_clauses.shape}"
            )
        n_clauses = raw_clauses.shape[0]
        if n_clauses > 0:
            if not np.issubdtype(raw_clauses.dtype, np.integer):
                raise ValueError(
                    f"clauses must have an integer dtype, got {raw_clauses.dtype}"
                )
            clauses_i64 = raw_clauses.astype(np.int64, copy=False)
            if np.any((clauses_i64 < 0) | (clauses_i64 >= n_vars)):
                raise ValueError(
                    f"All clause variable indices must satisfy 0 <= v < {n_vars}"
                )
            has_dup = (
                (clauses_i64[:, 0] == clauses_i64[:, 1])
                | (clauses_i64[:, 0] == clauses_i64[:, 2])
                | (clauses_i64[:, 1] == clauses_i64[:, 2])
            )
            if np.any(has_dup):
                raise ValueError(
                    "Each 3-XORSAT clause must contain 3 distinct variable indices"
                )
            clauses_arr = clauses_i64.astype(np.int32, copy=True)
        else:
            clauses_arr = np.empty((0, 3), dtype=np.int32)

        raw_rhs = np.asarray(self.rhs)
        if raw_rhs.ndim != 1 or raw_rhs.shape[0] != n_clauses:
            raise ValueError(f"rhs must have shape ({n_clauses},), got {raw_rhs.shape}")
        if n_clauses > 0:
            if raw_rhs.dtype == np.bool_:
                rhs_arr = raw_rhs.astype(np.int32, copy=True)
            elif np.issubdtype(raw_rhs.dtype, np.integer):
                rhs_i64 = raw_rhs.astype(np.int64, copy=False)
                if np.any((rhs_i64 != 0) & (rhs_i64 != 1)):
                    raise ValueError("rhs entries must be in {0, 1}")
                rhs_arr = rhs_i64.astype(np.int32, copy=True)
            else:
                raise ValueError(
                    f"rhs must have integer or bool dtype, got {raw_rhs.dtype}"
                )
        else:
            rhs_arr = np.empty((0,), dtype=np.int32)

        clauses_arr.flags.writeable = False
        rhs_arr.flags.writeable = False
        object.__setattr__(self, "clauses", clauses_arr)
        object.__setattr__(self, "rhs", rhs_arr)

    @property
    def n_clauses(self) -> int:
        """Number of XOR parity equations in the instance."""
        return int(self.clauses.shape[0])

    @property
    def alpha(self) -> float:
        """Clause-to-variable ratio (``n_clauses / n_vars``)."""
        return float(self.n_clauses / self.n_vars)

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing this 3-XORSAT instance."""
        return {
            "instance_id": self.instance_id,
            "n_vars": self.n_vars,
            "n_clauses": self.n_clauses,
            "alpha": self.alpha,
        }


class XORSAT3Problem(Problem[XORSAT3Instance, jax.Array, DualRailReadout]):
    """3-XORSAT benchmark problem implementing readout validation and evaluation."""

    name: str = "3xorsat"

    def validate_readout(
        self,
        readout: Any,
        network: stx.ReactionNetwork,
        instance: XORSAT3Instance,
    ) -> None:
        """Verify ``readout`` is a valid DualRailReadout matching ``network`` and ``instance``."""
        validate_dual_rail_readout(readout, network, instance.n_vars)

    def evaluate_batch(
        self,
        instance: XORSAT3Instance,
        assignments: jax.Array | np.ndarray | Any,
    ) -> BatchEvaluation:
        """Evaluate a batch of boolean assignments of shape ``(n_assignments, n_vars)``."""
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
        n_clauses = instance.n_clauses

        if n_clauses == 0:
            return BatchEvaluation(
                is_solved=jnp.ones(n_assignments, dtype=jnp.bool_),
                score=jnp.ones(n_assignments, dtype=jnp.float32),
                extra={"clauses_satisfied": jnp.zeros(n_assignments, dtype=jnp.int32)},
            )

        if n_assignments == 0:
            return BatchEvaluation(
                is_solved=jnp.empty(0, dtype=jnp.bool_),
                score=jnp.empty(0, dtype=jnp.float32),
                extra={"clauses_satisfied": jnp.empty(0, dtype=jnp.int32)},
            )

        clauses = jnp.asarray(instance.clauses, dtype=jnp.int32)
        rhs = jnp.asarray(instance.rhs, dtype=jnp.int32)
        parity = jnp.sum(arr[:, clauses].astype(jnp.int32), axis=-1) & 1
        clause_sat = parity == rhs[None, :]
        clauses_satisfied = jnp.sum(clause_sat, axis=-1, dtype=jnp.int32)
        is_solved = clauses_satisfied == n_clauses
        score = clauses_satisfied.astype(jnp.float32) / float(n_clauses)

        return BatchEvaluation(
            is_solved=is_solved,
            score=score,
            extra={"clauses_satisfied": clauses_satisfied},
        )


def generate_random_3xorsat_instance(
    n_vars: int,
    alpha: float,
    rng: np.random.Generator,
    instance_id: str,
    *,
    planted: bool = False,
) -> XORSAT3Instance:
    """Generate a uniform random 3-XORSAT instance (optionally planted)."""
    n_vars_int = _validate_int_ge(n_vars, min_value=3, name="n_vars")
    alpha_val = _validate_positive_float(alpha, name="alpha")
    if not isinstance(planted, bool):
        raise TypeError(f"planted must be a bool, got {type(planted).__name__}")

    n_clauses = max(1, round(alpha_val * n_vars_int))
    clauses = np.empty((n_clauses, 3), dtype=np.int32)
    for i in range(n_clauses):
        clauses[i] = rng.choice(n_vars_int, size=3, replace=False).astype(np.int32)

    if planted:
        sol = rng.integers(0, 2, size=n_vars_int, dtype=np.int32)
        rhs = (sol[clauses[:, 0]] ^ sol[clauses[:, 1]] ^ sol[clauses[:, 2]]).astype(
            np.int32
        )
    else:
        rhs = rng.integers(0, 2, size=n_clauses, dtype=np.int32)

    return XORSAT3Instance(
        instance_id=instance_id,
        n_vars=n_vars_int,
        clauses=clauses,
        rhs=rhs,
    )


def generate_random_3xorsat_suite(
    n_vars: int,
    alpha: float = 0.75,
    n_instances: int = 10,
    seed: int = 0,
    *,
    planted: bool = False,
    name: str | None = None,
) -> BenchmarkSuite[XORSAT3Instance]:
    """Generate a deterministic BenchmarkSuite of random 3-XORSAT instances."""
    n_vars_int = _validate_int_ge(n_vars, min_value=3, name="n_vars")
    alpha_val = _validate_positive_float(alpha, name="alpha")
    n_instances_int = _validate_n_instances(n_instances)
    seed_int = _validate_seed(seed)
    if not isinstance(planted, bool):
        raise TypeError(f"planted must be a bool, got {type(planted).__name__}")

    rng = np.random.default_rng(seed_int)
    instances = tuple(
        generate_random_3xorsat_instance(
            n_vars=n_vars_int,
            alpha=alpha_val,
            rng=rng,
            instance_id=f"xorsat3_{idx:04d}",
            planted=planted,
        )
        for idx in range(n_instances_int)
    )
    suffix = "planted" if planted else "unplanted"
    suite_name = (
        name
        if name is not None
        else f"random_3xorsat_n{n_vars_int}_a{alpha_val:g}_{suffix}"
    )
    return BenchmarkSuite(
        name=suite_name,
        problem_name=XORSAT3Problem.name,
        instances=instances,
        metadata={
            "n_vars": n_vars_int,
            "alpha": alpha_val,
            "n_instances": n_instances_int,
            "seed": seed_int,
            "planted": planted,
        },
    )


__all__ = [
    "XORSAT3Instance",
    "XORSAT3Problem",
    "generate_random_3xorsat_instance",
    "generate_random_3xorsat_suite",
]
