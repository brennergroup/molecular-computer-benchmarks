"""Random 3-SAT problem definition, readout, DIMACS I/O, and suite generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import stochastix as stx

from mcb.types import BatchEvaluation

from .base import BenchmarkSuite, BinaryPairReadout, Problem, ProblemInstance


def _validate_n_vars(n_vars: int) -> int:
    if isinstance(n_vars, bool) or not isinstance(n_vars, (int, np.integer)):
        raise TypeError(f"n_vars must be an integer >= 3, got {type(n_vars).__name__}")
    val = int(n_vars)
    if val < 3:
        raise ValueError(f"n_vars must be >= 3, got {val}")
    return val


@dataclass(frozen=True)
class SAT3Instance(ProblemInstance):
    """Immutable 3-SAT problem instance with 1-based signed DIMACS clauses."""

    instance_id: str
    n_vars: int
    clauses: np.ndarray

    def __post_init__(self) -> None:
        n_vars = _validate_n_vars(self.n_vars)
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
class SAT3Readout(BinaryPairReadout):
    """Dual-rail readout mapping each variable to (true_species, false_species)."""

    var_species: tuple[tuple[str, str], ...]

    def species_names(self) -> tuple[str, ...]:
        """Return flattened tuple of all 2 * n_vars readout species names."""
        return tuple(name for pair in self.var_species for name in pair)

    def extract(self, results: stx.SimulationResults) -> tuple[jax.Array, jax.Array]:
        """Extract (x_true, x_false) trajectory arrays of shape (..., n_t, n_vars)."""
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


class SAT3Problem(Problem[SAT3Instance, jax.Array, SAT3Readout]):
    """3-SAT benchmark problem implementing readout validation and batch evaluation."""

    name: str = "3sat"

    def validate_readout(
        self,
        readout: Any,
        network: stx.ReactionNetwork,
        instance: SAT3Instance,
    ) -> None:
        """Verify readout is a valid SAT3Readout matching network species and instance."""
        if not isinstance(readout, SAT3Readout):
            raise ValueError(  # noqa: TRY004
                f"Expected SAT3Readout, got {type(readout).__name__}"
            )
        if len(readout.var_species) != instance.n_vars:
            raise ValueError(
                f"SAT3Readout has {len(readout.var_species)} variable pairs, "
                f"expected {instance.n_vars}"
            )

        network_species = set(network.species)
        seen: set[str] = set()
        for var_idx, pair in enumerate(readout.var_species):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(
                    f"Readout entry for variable {var_idx} must be a 2-tuple/pair, "
                    f"got {pair!r}"
                )
            t_name, f_name = pair
            if not isinstance(t_name, str) or not isinstance(f_name, str):
                raise ValueError(  # noqa: TRY004
                    f"Readout species names for variable {var_idx} must be strings, "
                    f"got ({type(t_name).__name__}, {type(f_name).__name__})"
                )
            for species_name in (t_name, f_name):
                if species_name not in network_species:
                    raise ValueError(
                        f"Readout species {species_name!r} (variable {var_idx}) "
                        "is not in network.species"
                    )
                if species_name in seen:
                    raise ValueError(
                        f"Duplicate readout species {species_name!r}: all "
                        f"{2 * instance.n_vars} species must be distinct"
                    )
                seen.add(species_name)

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


def generate_random_3sat_instance(
    n_vars: int,
    alpha: float,
    rng: np.random.Generator,
    instance_id: str,
) -> SAT3Instance:
    """Generate a uniform random 3-SAT instance F_3(n_vars, round(alpha * n_vars))."""
    n_vars_int = _validate_n_vars(n_vars)
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float, np.integer, np.floating))
        or not (math.isfinite(float(alpha)) and float(alpha) > 0.0)
    ):
        raise ValueError(f"alpha must be finite and > 0, got {alpha!r}")

    n_clauses = max(1, round(float(alpha) * n_vars_int))
    clauses = np.empty((n_clauses, 3), dtype=np.int32)
    sign_choices = np.array([-1, 1], dtype=np.int32)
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
) -> BenchmarkSuite[SAT3Instance]:
    """Generate a deterministic BenchmarkSuite of uniform random 3-SAT instances."""
    if isinstance(n_instances, bool) or not isinstance(n_instances, (int, np.integer)):
        raise TypeError(
            f"n_instances must be an integer >= 1, got {type(n_instances).__name__}"
        )
    n_instances_int = int(n_instances)
    if n_instances_int < 1:
        raise ValueError(f"n_instances must be >= 1, got {n_instances_int}")

    rng = np.random.default_rng(seed)
    instances = tuple(
        generate_random_3sat_instance(
            n_vars=n_vars,
            alpha=alpha,
            rng=rng,
            instance_id=f"sat3_{idx:04d}",
        )
        for idx in range(n_instances_int)
    )
    suite_name = (
        name if name is not None else f"random_3sat_n{int(n_vars)}_a{float(alpha):g}"
    )
    return BenchmarkSuite(
        name=suite_name,
        problem_name=SAT3Problem.name,
        instances=instances,
        metadata={
            "n_vars": int(n_vars),
            "alpha": float(alpha),
            "n_instances": n_instances_int,
            "seed": int(seed),
        },
    )


__all__ = [
    "SAT3Instance",
    "SAT3Problem",
    "SAT3Readout",
    "generate_random_3sat_instance",
    "generate_random_3sat_suite",
]
