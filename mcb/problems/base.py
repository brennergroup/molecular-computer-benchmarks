"""Abstract problem, instance, readout, and suite contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar, runtime_checkable

import stochastix as stx

from mcb.types import BatchEvaluation

InstanceT = TypeVar("InstanceT")
SolutionT = TypeVar("SolutionT")
ReadoutSpecT = TypeVar("ReadoutSpecT")


@runtime_checkable
class ProblemInstance(Protocol):
    """Protocol for an individual problem instance."""

    instance_id: str

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing this instance."""
        ...


@runtime_checkable
class ReadoutSpec(Protocol):
    """Protocol describing how to read out variables from CRN species."""

    def species_names(self) -> tuple[str, ...]:
        """Return all species names referenced by this readout."""
        ...


@runtime_checkable
class Problem(Protocol[InstanceT, SolutionT, ReadoutSpecT]):
    """Protocol for an NP-hard benchmark problem family."""

    name: str

    def validate_readout(
        self,
        readout: ReadoutSpecT,
        network: stx.ReactionNetwork,
        instance: InstanceT,
    ) -> None:
        """Validate that readout matches network species and problem instance."""
        ...

    def evaluate_batch(
        self,
        instance: InstanceT,
        assignments: SolutionT,
    ) -> BatchEvaluation:
        """Evaluate a batch of candidate assignments against the instance."""
        ...


@dataclass(frozen=True)
class BenchmarkSuite[InstanceT]:
    """Immutable collection of problem instances for benchmarking."""

    name: str
    problem_name: str
    instances: tuple[InstanceT, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "BenchmarkSuite",
    "Problem",
    "ProblemInstance",
    "ReadoutSpec",
]
