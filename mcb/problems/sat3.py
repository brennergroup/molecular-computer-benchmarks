"""Random 3-SAT problem definition, readout, DIMACS I/O, and suite generation."""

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
class SAT3Instance(ProblemInstance):
    """Immutable 3-SAT problem instance with 1-based signed DIMACS clauses."""

    instance_id: str
    n_vars: int
    clauses: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "instance_id", _validate_instance_id(self.instance_id))
        n_vars = _validate_int_ge(self.n_vars, min_value=3, name="n_vars")
        object.__setattr__(self, "n_vars", n_vars)

        raw = np.asarray(self.clauses)
        if raw.ndim != 2 or raw.shape[1] != 3:
            raise ValueError(f"clauses must have shape (n_clauses, 3), got {raw.shape}")
        if raw.shape[0] > 0:
            if not np.issubdtype(raw.dtype, np.integer):
                raise ValueError(f"clauses must have an integer dtype, got {raw.dtype}")
            raw_i64 = raw.astype(np.int64, copy=False)
            abs_clauses = np.abs(raw_i64)
            if np.any((abs_clauses < 1) | (abs_clauses > n_vars)):
                raise ValueError(
                    f"All clause literals must satisfy 1 <= |lit| <= {n_vars}"
                )
            has_duplicate_var = (
                (abs_clauses[:, 0] == abs_clauses[:, 1])
                | (abs_clauses[:, 0] == abs_clauses[:, 2])
                | (abs_clauses[:, 1] == abs_clauses[:, 2])
            )
            if np.any(has_duplicate_var):
                raise ValueError(
                    "Each 3-SAT clause must contain 3 distinct variable indices"
                )
            arr = raw_i64.astype(np.int32, copy=True)
        else:
            arr = np.empty((0, 3), dtype=np.int32)

        arr.flags.writeable = False
        object.__setattr__(self, "clauses", arr)

    @property
    def n_clauses(self) -> int:
        """Number of clauses in the instance."""
        return int(self.clauses.shape[0])

    @property
    def alpha(self) -> float:
        """Clause-to-variable ratio (n_clauses / n_vars)."""
        return float(self.n_clauses / self.n_vars)

    def to_dimacs(self) -> str:
        """Serialize this 3-SAT instance to DIMACS CNF format."""
        lines = [f"p cnf {self.n_vars} {self.n_clauses}"]
        for a, b, c in self.clauses:
            lines.append(f"{int(a)} {int(b)} {int(c)} 0")
        return "\n".join(lines) + "\n"

    @classmethod
    def from_dimacs(cls, text: str, instance_id: str) -> SAT3Instance:
        """Parse a 3-SAT instance from DIMACS CNF text."""
        header_seen = False
        n_vars = 0
        expected_clauses = 0
        parsed_clauses: list[list[int]] = []
        current_clause: list[int] = []

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("c"):
                continue
            if stripped.startswith("%"):
                # SATLIB .cnf files terminate with '%' followed by '0'; treat '%'
                # after all declared clauses as EOF while still allowing '%' comments.
                if (
                    header_seen
                    and len(parsed_clauses) == expected_clauses
                    and not current_clause
                ):
                    break
                continue
            if stripped.startswith("p"):
                if header_seen:
                    raise ValueError("Duplicate 'p cnf' header in DIMACS text")
                parts = stripped.split()
                if len(parts) != 4 or parts[0] != "p" or parts[1].lower() != "cnf":
                    raise ValueError(f"Invalid DIMACS header line: {stripped!r}")
                try:
                    n_vars = int(parts[2])
                    expected_clauses = int(parts[3])
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid DIMACS header counts in line: {stripped!r}"
                    ) from exc
                if expected_clauses < 0:
                    raise ValueError(
                        f"DIMACS clause count must be >= 0, got {expected_clauses}"
                    )
                header_seen = True
                continue

            if not header_seen:
                raise ValueError("Clause data encountered before 'p cnf' header")

            for tok in stripped.split():
                try:
                    lit = int(tok)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid integer literal {tok!r} in DIMACS text"
                    ) from exc
                if lit == 0:
                    if len(current_clause) != 3:
                        raise ValueError(
                            "Each DIMACS clause must contain exactly 3 literals, "
                            f"got {len(current_clause)}: {current_clause}"
                        )
                    parsed_clauses.append(current_clause)
                    current_clause = []
                else:
                    current_clause.append(lit)

        if not header_seen:
            raise ValueError("Missing 'p cnf' header in DIMACS text")
        if current_clause:
            raise ValueError(
                f"Unterminated clause (missing trailing 0): {current_clause}"
            )
        if len(parsed_clauses) != expected_clauses:
            raise ValueError(
                f"DIMACS header declared {expected_clauses} clauses, "
                f"but parsed {len(parsed_clauses)}"
            )

        clauses_arr = (
            np.array(parsed_clauses, dtype=np.int32)
            if parsed_clauses
            else np.empty((0, 3), dtype=np.int32)
        )
        return cls(instance_id=instance_id, n_vars=n_vars, clauses=clauses_arr)

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing this 3-SAT instance."""
        return {
            "instance_id": self.instance_id,
            "n_vars": self.n_vars,
            "n_clauses": self.n_clauses,
            "alpha": self.alpha,
        }


@dataclass(frozen=True)
class SAT3Readout(DualRailReadout):
    """Dual-rail readout mapping each variable to ``(true_species, false_species)``."""


class SAT3Problem(Problem[SAT3Instance, jax.Array, DualRailReadout]):
    """3-SAT benchmark problem implementing readout validation and batch evaluation."""

    name: str = "3sat"

    def validate_readout(
        self,
        readout: Any,
        network: stx.ReactionNetwork,
        instance: SAT3Instance,
    ) -> None:
        """Verify readout is a valid SAT3Readout or DualRailReadout matching network species and instance."""
        validate_dual_rail_readout(
            readout,
            network,
            instance.n_vars,
            expected_name="SAT3Readout or DualRailReadout",
        )

    def evaluate_batch(
        self,
        instance: SAT3Instance,
        assignments: jax.Array | np.ndarray | Any,
    ) -> BatchEvaluation:
        """Evaluate a batch of boolean assignments of shape (n_assignments, n_vars)."""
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
                extra={
                    "clauses_satisfied": jnp.zeros(n_assignments, dtype=jnp.int32),
                },
            )

        if n_assignments == 0:
            return BatchEvaluation(
                is_solved=jnp.empty(0, dtype=jnp.bool_),
                score=jnp.empty(0, dtype=jnp.float32),
                extra={"clauses_satisfied": jnp.empty(0, dtype=jnp.int32)},
            )

        clauses = jnp.asarray(instance.clauses, dtype=jnp.int32)
        var_idx = jnp.abs(clauses) - 1
        is_positive = clauses > 0

        lit_vals = arr[:, var_idx]
        clause_sat = jnp.any(lit_vals == is_positive[None, :, :], axis=-1)
        clauses_satisfied = jnp.sum(clause_sat, axis=-1, dtype=jnp.int32)
        is_solved = clauses_satisfied == n_clauses
        score = clauses_satisfied.astype(jnp.float32) / float(n_clauses)

        return BatchEvaluation(
            is_solved=is_solved,
            score=score,
            extra={"clauses_satisfied": clauses_satisfied},
        )


_SAT_SIGN_PATTERNS = np.array(
    [
        [-1, -1, 1],
        [-1, 1, -1],
        [1, -1, -1],
        [-1, 1, 1],
        [1, -1, 1],
        [1, 1, -1],
        [1, 1, 1],
    ],
    dtype=np.int32,
)

# Zero-bias ("hard") planted 3-SAT (Barthel et al. 2002):
# p1 + 2*p2 + 3*p3 = 3/2 cancels single-variable literal-polarity bias, while
# p3 > 0 breaks complement (~sigma*) symmetry.
_PLANTED_P3: float = 0.08
_PLANTED_P1: float = 0.5 + _PLANTED_P3
_PLANTED_P2: float = 0.5 - 2.0 * _PLANTED_P3
_PLANTED_PATTERN_PROBS = np.array(
    [
        _PLANTED_P1 / 3.0,
        _PLANTED_P1 / 3.0,
        _PLANTED_P1 / 3.0,
        _PLANTED_P2 / 3.0,
        _PLANTED_P2 / 3.0,
        _PLANTED_P2 / 3.0,
        _PLANTED_P3,
    ],
    dtype=np.float64,
)
_PLANTED_PATTERN_PROBS /= _PLANTED_PATTERN_PROBS.sum()
_PLANTED_PATTERN_PROBS.flags.writeable = False


def generate_random_3sat_instance(
    n_vars: int,
    alpha: float,
    rng: np.random.Generator,
    instance_id: str,
    *,
    planted: bool = False,
) -> SAT3Instance:
    """Generate a uniform random 3-SAT instance ``F_3(n_vars, round(alpha * n_vars))``.

    When ``planted=True``, samples a hidden assignment and draws each clause
    from the zero-bias Barthel et al. (2002) planted 3-SAT distribution with
    clause-type probabilities ``(p1, p2, p3) = (0.58, 0.34, 0.08)`` satisfying
    ``p1 + 2*p2 + 3*p3 = 3/2``, which eliminates single-variable literal-polarity
    bias while breaking complement (``~sigma*``) symmetry.
    """
    n_vars_int = _validate_int_ge(n_vars, min_value=3, name="n_vars")
    alpha_val = _validate_positive_float(alpha, name="alpha")
    if not isinstance(planted, bool):
        raise TypeError(f"planted must be a bool, got {type(planted).__name__}")

    n_clauses = max(1, round(alpha_val * n_vars_int))
    clauses = np.empty((n_clauses, 3), dtype=np.int32)
    sign_choices = np.array([-1, 1], dtype=np.int32)
    if planted:
        sol_signs = rng.choice(sign_choices, size=n_vars_int, replace=True)
        pat_idx = rng.choice(7, size=n_clauses, p=_PLANTED_PATTERN_PROBS)
        for i in range(n_clauses):
            vars_idx = rng.choice(n_vars_int, size=3, replace=False)
            signs = sol_signs[vars_idx] * _SAT_SIGN_PATTERNS[pat_idx[i]]
            clauses[i] = (vars_idx + 1).astype(np.int32) * signs
    else:
        for i in range(n_clauses):
            vars_chosen = rng.choice(n_vars_int, size=3, replace=False) + 1
            signs = rng.choice(sign_choices, size=3, replace=True)
            clauses[i] = vars_chosen.astype(np.int32) * signs

    return SAT3Instance(instance_id=instance_id, n_vars=n_vars_int, clauses=clauses)


def generate_random_3sat_suite(
    n_vars: int,
    alpha: float,
    n_instances: int,
    seed: int = 0,
    name: str | None = None,
    *,
    planted: bool = False,
) -> BenchmarkSuite[SAT3Instance]:
    """Generate a deterministic BenchmarkSuite of random 3-SAT instances (optionally planted)."""
    n_vars_int = _validate_int_ge(n_vars, min_value=3, name="n_vars")
    alpha_val = _validate_positive_float(alpha, name="alpha")
    n_instances_int = _validate_n_instances(n_instances)
    seed_int = _validate_seed(seed)
    if not isinstance(planted, bool):
        raise TypeError(f"planted must be a bool, got {type(planted).__name__}")

    rng = np.random.default_rng(seed_int)
    instances = tuple(
        generate_random_3sat_instance(
            n_vars=n_vars_int,
            alpha=alpha_val,
            rng=rng,
            instance_id=f"sat3_{idx:04d}",
            planted=planted,
        )
        for idx in range(n_instances_int)
    )
    default_name = f"random_3sat_n{n_vars_int}_a{alpha_val:g}"
    if planted:
        default_name = f"{default_name}_planted"
    suite_name = name if name is not None else default_name
    return BenchmarkSuite(
        name=suite_name,
        problem_name=SAT3Problem.name,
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
    "SAT3Instance",
    "SAT3Problem",
    "SAT3Readout",
    "generate_random_3sat_instance",
    "generate_random_3sat_suite",
]
