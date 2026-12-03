"""Decoder, soft-decoder, discretizer, and readout abstract base classes."""

from __future__ import annotations

from abc import ABC, abstractmethod

import jax
import stochastix as stx

from mcb.problems.base import BinaryPairReadout
from mcb.types import DecodedBatch


def _validate_component_name(name: object, owner: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{owner}.name must be a non-empty string, got {name!r}")
    return name


class Decoder[ReadoutSpecT, SolutionT](ABC):
    """Abstract base class mapping simulation results and readout to hard assignments.

    Contract notes for subclasses:
    - ``name`` must be a non-empty string.
    - ``requires_trajectory`` (defaults to ``False``) tells ``simulate_system``
      whether full SSA trajectories are saved. Note that ``save_propensities``
      remains ``False`` by default, so trajectory decoders calling
      ``results.interpolate(...)`` must pass ``time_kernel_bw=0``.
    - ``T`` may be ``None`` (e.g., standalone decoding); fall back to
      ``jnp.max(results.t[..., -1])`` if the horizon is needed.
    - ``key`` is a JAX PRNG key used for stochastic decoding/tie-breaking and must
      produce deterministic results when given the same key.
    - Returned :class:`mcb.types.DecodedBatch`: ``replicate_ids`` must be either a
      1D integer array of replicate indices in ``[0, n_replicates)`` (TTS99 scaled
      by ``T``) or ``None`` for ensemble-pooled decoding (TTS99 scaled by
      ``n_replicates * T``). Optional ``valid`` boolean mask enables abstention.
    """

    name: str
    requires_trajectory: bool = False

    @abstractmethod
    def decode(
        self,
        results: stx.SimulationResults,
        readout: ReadoutSpecT,
        *,
        key: jax.Array | None = None,
        T: float | None = None,
    ) -> DecodedBatch[SolutionT]:
        """Decode simulation results into a batch of hard assignments."""


class Discretizer[SolutionT](ABC):
    """Abstract base class converting soft probabilities into hard assignments.

    Contract notes for subclasses:
    - ``name`` must be a non-empty string.
    - ``discretize`` returns ``(assignments, replicate_ids, valid)``, where
      ``replicate_ids`` is ``None`` for unbatched/pooled probability inputs or a
      1D integer array of shape ``(n_assignments,)`` mapping each assignment back
      to a replicate index in ``[0, n_replicates)``, and ``valid`` is ``None`` or
      a 1D boolean array of shape ``(n_assignments,)``.
    - Stochastic discretizers must require and consume a JAX PRNG ``key`` cleanly.
    """

    name: str

    @abstractmethod
    def discretize(
        self,
        probs: jax.Array,
        *,
        key: jax.Array | None = None,
    ) -> tuple[SolutionT, jax.Array | None, jax.Array | None]:
        """Return ``(assignments, replicate_ids, valid_mask)``."""


class SoftDecoder[ReadoutSpecT](ABC):
    """Abstract base class mapping simulation results and readout to soft probabilities.

    Contract notes for subclasses:
    - ``name`` must be a non-empty string, and ``requires_trajectory`` defaults to ``False``.
    - ``decode_probs`` must return finite JAX probability arrays in ``[0.0, 1.0]``:
      shape ``(R, n_vars)`` or ``(n_vars,)`` for binary problems, or
      ``(R, n_vars, k)`` / ``(n_vars, k)`` for ``k``-class problems.
    - Use :meth:`with_discretizer` to compose with any :class:`Discretizer`.
    """

    name: str
    requires_trajectory: bool = False

    @abstractmethod
    def decode_probs(
        self,
        results: stx.SimulationResults,
        readout: ReadoutSpecT,
        *,
        T: float | None = None,
    ) -> jax.Array:
        """Return probability estimates in ``[0, 1]``."""

    def with_discretizer[SolutionT](
        self,
        discretizer: Discretizer[SolutionT],
    ) -> SoftToHardDecoder[ReadoutSpecT, SolutionT]:
        """Compose this soft decoder with ``discretizer`` into a hard :class:`Decoder`."""
        return SoftToHardDecoder(self, discretizer)


class SoftToHardDecoder[ReadoutSpecT, SolutionT](Decoder[ReadoutSpecT, SolutionT]):
    """Compose a :class:`SoftDecoder` and a :class:`Discretizer` into a hard :class:`Decoder`."""

    def __init__(
        self,
        soft_decoder: SoftDecoder[ReadoutSpecT],
        discretizer: Discretizer[SolutionT],
    ) -> None:
        if not isinstance(soft_decoder, SoftDecoder):
            raise TypeError(
                f"Expected a SoftDecoder instance, got {type(soft_decoder).__name__}"
            )
        if not isinstance(discretizer, Discretizer):
            raise TypeError(
                f"Expected a Discretizer instance, got {type(discretizer).__name__}"
            )
        soft_name = _validate_component_name(
            getattr(soft_decoder, "name", None), "soft_decoder"
        )
        disc_name = _validate_component_name(
            getattr(discretizer, "name", None), "discretizer"
        )
        req_traj = getattr(soft_decoder, "requires_trajectory", None)
        if not isinstance(req_traj, bool):
            raise TypeError(
                "soft_decoder.requires_trajectory must be a bool, "
                f"got {type(req_traj).__name__}"
            )
        self.soft_decoder = soft_decoder
        self.discretizer = discretizer
        self.name: str = f"{soft_name}+{disc_name}"
        self.requires_trajectory: bool = req_traj

    def decode(
        self,
        results: stx.SimulationResults,
        readout: ReadoutSpecT,
        *,
        key: jax.Array | None = None,
        T: float | None = None,
    ) -> DecodedBatch[SolutionT]:
        """Compute soft probabilities and discretize into hard assignments."""
        probs = self.soft_decoder.decode_probs(results, readout, T=T)
        assignments, replicate_ids, valid = self.discretizer.discretize(probs, key=key)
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
