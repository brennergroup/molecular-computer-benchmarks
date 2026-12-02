"""Decoder, soft-decoder, discretizer, and readout protocols."""

from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable

import numpy as np
import stochastix as stx

from mcb.types import DecodedBatch

ReadoutSpecT = TypeVar("ReadoutSpecT")
SolutionT = TypeVar("SolutionT")


@runtime_checkable
class BinaryPairReadout(Protocol):
    """Protocol for readouts exposing paired (true, false) species trajectories."""

    def extract(self, results: stx.SimulationResults) -> tuple[np.ndarray, np.ndarray]:
        """Return (x_true, x_false), each of shape (..., n_timepoints, n_vars)."""
        ...


@runtime_checkable
class Decoder(Protocol[ReadoutSpecT, SolutionT]):
    """Protocol mapping simulation results and readout to hard assignments."""

    name: str
    requires_trajectory: bool

    def decode(
        self,
        results: stx.SimulationResults,
        readout: ReadoutSpecT,
        *,
        rng: np.random.Generator | None = None,
        T: float | None = None,
    ) -> DecodedBatch[SolutionT]:
        """Decode simulation results into a batch of hard assignments."""
        ...


@runtime_checkable
class SoftDecoder(Protocol[ReadoutSpecT]):
    """Protocol mapping simulation results and readout to soft probabilities."""

    name: str
    requires_trajectory: bool

    def decode_probs(
        self,
        results: stx.SimulationResults,
        readout: ReadoutSpecT,
        *,
        T: float | None = None,
    ) -> np.ndarray:
        """Return probability estimates in [0, 1], e.g. shape (R, n_vars) or (n_vars,)."""
        ...


@runtime_checkable
class Discretizer(Protocol[SolutionT]):
    """Protocol converting soft probabilities into hard assignments."""

    name: str

    def discretize(
        self,
        probs: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[SolutionT, np.ndarray | None, np.ndarray | None]:
        """Return (assignments, replicate_ids, valid_mask)."""
        ...


class SoftToHardDecoder[ReadoutSpecT, SolutionT]:
    """Compose a SoftDecoder and a Discretizer into a hard Decoder."""

    def __init__(
        self,
        soft_decoder: SoftDecoder[ReadoutSpecT],
        discretizer: Discretizer[SolutionT],
    ) -> None:
        self.soft_decoder = soft_decoder
        self.discretizer = discretizer
        self.name: str = f"{soft_decoder.name}+{discretizer.name}"
        self.requires_trajectory: bool = soft_decoder.requires_trajectory

    def decode(
        self,
        results: stx.SimulationResults,
        readout: ReadoutSpecT,
        *,
        rng: np.random.Generator | None = None,
        T: float | None = None,
    ) -> DecodedBatch[SolutionT]:
        """Compute soft probabilities and discretize into hard assignments."""
        probs = self.soft_decoder.decode_probs(results, readout, T=T)
        assignments, replicate_ids, valid = self.discretizer.discretize(probs, rng=rng)
        return DecodedBatch(
            assignments=assignments,
            replicate_ids=replicate_ids,
            valid=valid,
            probs=probs,
        )

    def __repr__(self) -> str:
        return (
            f"SoftToHardDecoder(soft_decoder={self.soft_decoder!r}, "
            f"discretizer={self.discretizer!r})"
        )


__all__ = [
    "BinaryPairReadout",
    "Decoder",
    "Discretizer",
    "SoftDecoder",
    "SoftToHardDecoder",
]
