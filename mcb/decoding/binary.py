"""Baseline decoders operating on generic BinaryPairReadout trajectories."""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
import stochastix as stx

from mcb.decoding.base import (
    BinaryPairReadout,
    Decoder,
    SoftDecoder,
    _build_tail_grid,
    _validate_tail_params,
)
from mcb.decoding.discretizers import (
    TiePolicy,
    resolve_binary_ties,
    validate_tie_policy,
)
from mcb.types import DecodedBatch


def _extract_pair(
    results: stx.SimulationResults,
    readout: BinaryPairReadout,
) -> tuple[jax.Array, jax.Array]:
    """Validate ``readout`` and extract batched ``(x_true, x_false)`` JAX arrays."""
    if not isinstance(readout, BinaryPairReadout):
        raise TypeError(f"Expected a BinaryPairReadout, got {type(readout).__name__}")

    x_t, x_f = readout.extract(results)
    x_t_arr = jnp.asarray(x_t)
    x_f_arr = jnp.asarray(x_f)
    if x_t_arr.shape != x_f_arr.shape:
        raise ValueError(
            f"Readout extracted mismatched shapes {x_t_arr.shape} vs {x_f_arr.shape}"
        )
    if x_t_arr.ndim == 2:
        x_t_arr = x_t_arr[None, :, :]
        x_f_arr = x_f_arr[None, :, :]
    elif x_t_arr.ndim != 3:
        raise ValueError(
            f"Expected 2D or 3D readout trajectories, got shape {x_t_arr.shape}"
        )
    if x_t_arr.shape[1] < 1:
        raise ValueError(
            f"Expected at least 1 timepoint in readout trajectories, got {x_t_arr.shape}"
        )
    return x_t_arr, x_f_arr


def _safe_ratio(numerator: jax.Array, denominator: jax.Array) -> jax.Array:
    """Compute ``numerator / denominator`` with safe ``0/0 -> 0.5`` and clean grads."""
    safe_den = jnp.where(denominator > 0.0, denominator, 1.0)
    return jnp.where(denominator > 0.0, numerator / safe_den, 0.5)


class FinalMajorityDecoder(Decoder[BinaryPairReadout, jax.Array]):
    """Hard decoder comparing final true vs. false species counts per replicate."""

    def __init__(self, tie_policy: TiePolicy = "false") -> None:
        self.tie_policy: TiePolicy = validate_tie_policy(tie_policy)
        self.name: str = "final_majority"
        self.requires_trajectory: bool = False

    def decode(
        self,
        results: stx.SimulationResults,
        readout: BinaryPairReadout,
        *,
        key: jax.Array | None = None,
        T: float | None = None,
    ) -> DecodedBatch[jax.Array]:
        """Decode final-timepoint majority vote across paired species."""
        del T
        x_t, x_f = _extract_pair(results, readout)
        t_end = x_t[:, -1, :]
        f_end = x_f[:, -1, :]
        base_true = t_end > f_end
        ties = t_end == f_end
        assignments, valid = resolve_binary_ties(base_true, ties, self.tie_policy, key)
        replicate_ids = jnp.arange(x_t.shape[0], dtype=jnp.int32)
        return DecodedBatch(
            assignments=assignments,
            replicate_ids=replicate_ids,
            valid=valid,
        )

    def __repr__(self) -> str:
        return f"FinalMajorityDecoder(tie_policy={self.tie_policy!r})"


class FinalRatioSoftDecoder(SoftDecoder[BinaryPairReadout]):
    """Soft decoder estimating probabilities from final ``x_T / (x_T + x_F)``."""

    def __init__(self) -> None:
        self.name: str = "final_ratio"
        self.requires_trajectory: bool = False

    def decode_probs(
        self,
        results: stx.SimulationResults,
        readout: BinaryPairReadout,
        *,
        T: float | None = None,
    ) -> jax.Array:
        """Compute final-state true-to-total ratios per replicate and variable."""
        del T
        x_t, x_f = _extract_pair(results, readout)
        dtype = jnp.result_type(x_t.dtype, x_f.dtype, jnp.float32)
        t_end = x_t[:, -1, :].astype(dtype)
        f_end = x_f[:, -1, :].astype(dtype)
        return _safe_ratio(t_end, t_end + f_end)

    def __repr__(self) -> str:
        return "FinalRatioSoftDecoder()"


class TailMeanRatioSoftDecoder(SoftDecoder[BinaryPairReadout]):
    """Soft decoder computing ``mean(x_T) / (mean(x_T) + mean(x_F))`` over a tail grid."""

    def __init__(
        self,
        tail_fraction: float = 0.2,
        n_grid: int = 20,
        time_kernel_bw: float | jax.Array | Literal["adaptive"] = 0,
    ) -> None:
        frac, grid_size = _validate_tail_params(tail_fraction, n_grid)
        self.tail_fraction: float = frac
        self.n_grid: int = grid_size
        self.time_kernel_bw = time_kernel_bw
        self.name: str = "tail_mean_ratio"
        self.requires_trajectory: bool = True

    def decode_probs(
        self,
        results: stx.SimulationResults,
        readout: BinaryPairReadout,
        *,
        T: float | None = None,
    ) -> jax.Array:
        """Interpolate over the tail window and compute mean true-to-total ratios."""
        if not isinstance(readout, BinaryPairReadout):
            raise TypeError(
                f"Expected a BinaryPairReadout, got {type(readout).__name__}"
            )

        t_grid = _build_tail_grid(
            results,
            T=T,
            tail_fraction=self.tail_fraction,
            n_grid=self.n_grid,
        )
        # Default time_kernel_bw=0 works even when save_propensities=False.
        interp = results.interpolate(t_grid, time_kernel_bw=self.time_kernel_bw)
        x_t, x_f = _extract_pair(interp, readout)
        dtype = jnp.result_type(x_t.dtype, x_f.dtype, jnp.float32)
        mean_t = jnp.mean(x_t.astype(dtype), axis=-2)
        mean_f = jnp.mean(x_f.astype(dtype), axis=-2)
        return _safe_ratio(mean_t, mean_t + mean_f)

    def __repr__(self) -> str:
        return (
            f"TailMeanRatioSoftDecoder(tail_fraction={self.tail_fraction!r}, "
            f"n_grid={self.n_grid!r}, time_kernel_bw={self.time_kernel_bw!r})"
        )


__all__ = [
    "FinalMajorityDecoder",
    "FinalRatioSoftDecoder",
    "TailMeanRatioSoftDecoder",
]
