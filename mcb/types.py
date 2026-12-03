"""Core data contracts and configuration types for mcb."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Any

import jax
import numpy as np
import stochastix as stx


@dataclass(frozen=True)
class MolecularSystem[ReadoutSpecT]:
    """Compiled CRN system with initial state and readout specification."""

    network: stx.ReactionNetwork
    x0: dict[str, float | int] | jax.Array | np.ndarray | Any
    readout: ReadoutSpecT
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimConfig:
    """Configuration for exact stochastic simulation via DirectMethod."""

    T: float = 100.0
    max_steps: int = 100_000
    n_replicates: int = 64
    sim_seed: int = 0
    save_trajectory: bool = False
    save_propensities: bool = False
    replicate_batch_size: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.T, bool) or not (
            isinstance(self.T, (int, float, np.integer, np.floating))
            and math.isfinite(float(self.T))
            and float(self.T) > 0
        ):
            raise ValueError(f"T must be finite and > 0, got {self.T!r}")
        for field_name, value in (
            ("max_steps", self.max_steps),
            ("n_replicates", self.n_replicates),
            ("sim_seed", self.sim_seed),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(
                    f"{field_name} must be an integer, got {type(value).__name__}"
                )
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps!r}")
        if self.n_replicates < 1:
            raise ValueError(f"n_replicates must be >= 1, got {self.n_replicates!r}")
        if not isinstance(self.save_trajectory, bool):
            raise TypeError(
                f"save_trajectory must be a bool, got {type(self.save_trajectory).__name__}"
            )
        if not isinstance(self.save_propensities, bool):
            raise TypeError(
                f"save_propensities must be a bool, got {type(self.save_propensities).__name__}"
            )
        if self.replicate_batch_size is not None:
            if isinstance(self.replicate_batch_size, bool) or not isinstance(
                self.replicate_batch_size, (int, np.integer)
            ):
                raise TypeError(
                    "replicate_batch_size must be an integer or None, "
                    f"got {type(self.replicate_batch_size).__name__}"
                )
            if self.replicate_batch_size < 1:
                raise ValueError(
                    "replicate_batch_size must be None or >= 1, "
                    f"got {self.replicate_batch_size!r}"
                )


@dataclass(frozen=True)
class ValidationConfig:
    """Validation rules and resource limits for compiled MolecularSystems."""

    allow_custom_kinetics: bool = True
    check_propensity_sanity: bool = True
    require_integer_x0: bool = False
    max_species: int | None = None
    max_reactions: int | None = None
    max_total_molecules: float | None = None
    max_reaction_order: int | None = None

    def __post_init__(self) -> None:
        for flag_name, flag_val in (
            ("allow_custom_kinetics", self.allow_custom_kinetics),
            ("check_propensity_sanity", self.check_propensity_sanity),
            ("require_integer_x0", self.require_integer_x0),
        ):
            if not isinstance(flag_val, bool):
                raise TypeError(
                    f"{flag_name} must be a bool, got {type(flag_val).__name__}"
                )

        for cap_name, cap_val, min_val in (
            ("max_species", self.max_species, 1),
            ("max_reactions", self.max_reactions, 1),
            ("max_reaction_order", self.max_reaction_order, 0),
        ):
            if cap_val is not None:
                if isinstance(cap_val, bool) or not isinstance(
                    cap_val, (int, np.integer)
                ):
                    raise TypeError(
                        f"{cap_name} must be an integer or None, "
                        f"got {type(cap_val).__name__}"
                    )
                if cap_val < min_val:
                    raise ValueError(
                        f"{cap_name} must be None or >= {min_val}, got {cap_val!r}"
                    )

        if self.max_total_molecules is not None:
            if isinstance(self.max_total_molecules, bool) or not isinstance(
                self.max_total_molecules,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(
                    "max_total_molecules must be a real number or None, "
                    f"got {type(self.max_total_molecules).__name__}"
                )
            max_mol = float(self.max_total_molecules)
            if not (math.isfinite(max_mol) and max_mol >= 0.0):
                raise ValueError(
                    "max_total_molecules must be None, finite, and >= 0, "
                    f"got {self.max_total_molecules!r}"
                )


@dataclass(frozen=True)
class SimStats:
    """Summary statistics collected from a simulation run."""

    n_species: int
    n_reactions: int
    total_initial_molecules: float
    n_replicates: int
    overflow_rate: float
    mean_final_time: float
    mean_steps: float | None
    wall_time_s: float


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=["assignments", "replicate_ids", "valid", "probs"],
    meta_fields=["metadata"],
)
@dataclass(frozen=True)
class DecodedBatch[SolutionT]:
    """Hard assignments decoded from simulation results."""

    assignments: SolutionT
    replicate_ids: jax.Array | np.ndarray | None = None
    valid: jax.Array | np.ndarray | None = None
    probs: jax.Array | np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=["is_solved", "score", "extra"],
    meta_fields=[],
)
@dataclass(frozen=True)
class BatchEvaluation:
    """Problem-specific evaluation results for a batch of candidate assignments."""

    is_solved: jax.Array | np.ndarray
    score: jax.Array | np.ndarray
    extra: dict[str, jax.Array | np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class InstanceReport:
    """Benchmark evaluation report for a single problem instance."""

    instance_id: str
    problem_metadata: dict[str, Any]
    sim_stats: SimStats
    n_assignments: int
    valid_rate: float
    solve_rate: float
    mean_score: float
    mean_score_valid: float | None
    best_score: float
    tts99: float | None
    decoder_metadata: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkReport:
    """Aggregated benchmark evaluation report across a suite of instances."""

    problem_name: str
    suite_name: str
    submission_name: str
    decoder_name: str
    sim_config: SimConfig
    validation_config: ValidationConfig
    instance_reports: tuple[InstanceReport, ...]
    summary: dict[str, float | int | None]


__all__ = [
    "BatchEvaluation",
    "BenchmarkReport",
    "DecodedBatch",
    "InstanceReport",
    "MolecularSystem",
    "SimConfig",
    "SimStats",
    "ValidationConfig",
]
