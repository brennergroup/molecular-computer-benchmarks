"""Abstract problem, instance, readout, and suite contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import jax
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


__all__ = [
    "BenchmarkSuite",
    "BinaryPairReadout",
    "Problem",
    "ProblemInstance",
    "ReadoutSpec",
]
