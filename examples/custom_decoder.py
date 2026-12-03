"""Custom SoftDecoder and trajectory-based hard Decoder examples."""

from __future__ import annotations

import math
from typing import Literal

import jax
import jax.numpy as jnp
import stochastix as stx

from mcb.decoding.base import BinaryPairReadout, Decoder, SoftDecoder
from mcb.decoding.discretizers import (
    TiePolicy,
    resolve_binary_ties,
    validate_tie_policy,
)
from mcb.types import DecodedBatch


class EnsembleMeanSoftDecoder(SoftDecoder[BinaryPairReadout]):
    """Pool final true-to-total ratios across all replicates into a 1D soft vector.

    Because the returned probabilities have shape ``(n_vars,)`` rather than
    ``(R, n_vars)``, downstream discretizers produce ``replicate_ids=None``,
    so ``mcb`` automatically scales TTS99 by ``n_replicates * T``.
    """

    name: str = "ensemble_mean"
    requires_trajectory: bool = False

    def decode_probs(
        self,
        results: stx.SimulationResults,
        readout: BinaryPairReadout,
        *,
        T: float | None = None,
    ) -> jax.Array:
        """Compute ensemble-averaged final ``x_T / (x_T + x_F)`` probabilities."""
        del T
        if not isinstance(readout, BinaryPairReadout):
            raise TypeError(
                f"Expected a BinaryPairReadout, got {type(readout).__name__}"
            )
        x_t, x_f = readout.extract(results)
        dtype = jnp.result_type(x_t.dtype, x_f.dtype, jnp.float32)
        t_end = jnp.asarray(x_t, dtype=dtype)[..., -1, :]
        f_end = jnp.asarray(x_f, dtype=dtype)[..., -1, :]
        if t_end.ndim == 1:
            t_end = t_end[None, :]
            f_end = f_end[None, :]
        total = t_end + f_end
        safe_total = jnp.where(total > 0.0, total, 1.0)
        per_rep_probs = jnp.where(total > 0.0, t_end / safe_total, 0.5)
        return jnp.mean(per_rep_probs, axis=0)


class TailMajorityHardDecoder(Decoder[BinaryPairReadout, jax.Array]):
    """Hard trajectory decoder comparing time-averaged ``x_T`` vs ``x_F`` over a tail window."""

    def __init__(
        self,
        tail_fraction: float = 0.25,
        n_grid: int = 20,
        tie_policy: TiePolicy = "false",
        time_kernel_bw: float | jax.Array | Literal["adaptive"] = 0,
    ) -> None:
        if not (math.isfinite(tail_fraction) and 0.0 < tail_fraction <= 1.0):
            raise ValueError(
                f"tail_fraction must be in (0.0, 1.0], got {tail_fraction!r}"
            )
        if n_grid < 2:
            raise ValueError(f"n_grid must be >= 2, got {n_grid!r}")
        self.tail_fraction = float(tail_fraction)
        self.n_grid = int(n_grid)
        self.tie_policy: TiePolicy = validate_tie_policy(tie_policy)
        self.time_kernel_bw = time_kernel_bw
        self.name: str = "tail_majority"
        self.requires_trajectory: bool = True

    def decode(
        self,
        results: stx.SimulationResults,
        readout: BinaryPairReadout,
        *,
        key: jax.Array | None = None,
        T: float | None = None,
    ) -> DecodedBatch[jax.Array]:
        """Interpolate with ``time_kernel_bw=0`` and take a tail-window majority vote."""
        if not isinstance(readout, BinaryPairReadout):
            raise TypeError(
                f"Expected a BinaryPairReadout, got {type(readout).__name__}"
            )

        if T is not None:
            if isinstance(T, jax.core.Tracer):
                t_end: float | jax.Array = T
            else:
                if not (math.isfinite(float(T)) and float(T) >= 0.0):
                    raise ValueError(f"T must be finite and >= 0, got {T!r}")
                t_end = float(T)
        else:
            t_end = jnp.max(results.t[..., -1])

        t_grid = jnp.linspace((1.0 - self.tail_fraction) * t_end, t_end, self.n_grid)
        # stochastix requires time_kernel_bw=0 when save_propensities=False.
        interp = results.interpolate(t_grid, time_kernel_bw=self.time_kernel_bw)
        x_t, x_f = readout.extract(interp)
        x_t_arr = jnp.asarray(x_t)
        x_f_arr = jnp.asarray(x_f)
        if x_t_arr.ndim == 2:
            x_t_arr = x_t_arr[None, :, :]
            x_f_arr = x_f_arr[None, :, :]

        dtype = jnp.result_type(x_t_arr.dtype, x_f_arr.dtype, jnp.float32)
        mean_t = jnp.mean(x_t_arr.astype(dtype), axis=-2)
        mean_f = jnp.mean(x_f_arr.astype(dtype), axis=-2)
        assignments, valid = resolve_binary_ties(
            mean_t > mean_f,
            mean_t == mean_f,
            self.tie_policy,
            key,
        )
        return DecodedBatch(
            assignments=assignments,
            replicate_ids=jnp.arange(x_t_arr.shape[0], dtype=jnp.int32),
            valid=valid,
        )
