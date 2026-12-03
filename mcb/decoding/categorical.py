"""Baseline decoders operating on generic CategoricalReadout trajectories."""

from __future__ import annotations

from typing import Literal, cast

import jax
import jax.numpy as jnp
import stochastix as stx

from mcb.decoding.base import (
    CategoricalReadout,
    Decoder,
    SoftDecoder,
    _build_tail_grid,
    _validate_tail_params,
)
from mcb.types import DecodedBatch

CategoricalTiePolicy = Literal["first", "random", "invalid"]
_VALID_CATEGORICAL_TIE_POLICIES: tuple[str, ...] = ("first", "random", "invalid")


def validate_categorical_tie_policy(tie_policy: str) -> CategoricalTiePolicy:
    """Validate that ``tie_policy`` is a supported categorical tie-breaking mode."""
    if tie_policy not in _VALID_CATEGORICAL_TIE_POLICIES:
        raise ValueError(
            f"Invalid tie_policy {tie_policy!r}; expected one of "
            f"{_VALID_CATEGORICAL_TIE_POLICIES}"
        )
    return cast(CategoricalTiePolicy, tie_policy)


def _extract_categorical(
    results: stx.SimulationResults,
    readout: CategoricalReadout,
) -> jax.Array:
    """Validate ``readout`` and extract batched ``(R, n_t, n_vars, k)`` counts."""
    if not isinstance(readout, CategoricalReadout):
        raise TypeError(f"Expected a CategoricalReadout, got {type(readout).__name__}")

    arr = jnp.asarray(readout.extract(results))
    if arr.ndim == 3:
        arr = arr[None, :, :, :]
    elif arr.ndim != 4:
        raise ValueError(
            f"Expected 3D or 4D categorical readout trajectories, got shape {arr.shape}"
        )
    if arr.shape[1] < 1:
        raise ValueError(
            f"Expected at least 1 timepoint in categorical trajectories, got {arr.shape}"
        )
    if arr.shape[3] < 1:
        raise ValueError(
            f"Expected at least 1 class in categorical trajectories, got {arr.shape}"
        )
    return arr


def _safe_simplex_ratio(counts: jax.Array) -> jax.Array:
    """Normalize class counts along the last axis with safe ``0/0 -> 1/k`` grads."""
    n_classes = counts.shape[-1]
    totals = jnp.sum(counts, axis=-1, keepdims=True)
    safe_totals = jnp.where(totals > 0.0, totals, 1.0)
    return jnp.where(totals > 0.0, counts / safe_totals, 1.0 / float(n_classes))


class FinalArgmaxDecoder(Decoder[CategoricalReadout, jax.Array]):
    """Hard decoder taking argmax over final class species counts per replicate."""

    def __init__(self, tie_policy: CategoricalTiePolicy = "first") -> None:
        self.tie_policy: CategoricalTiePolicy = validate_categorical_tie_policy(
            tie_policy
        )
        self.name: str = "final_argmax"
        self.requires_trajectory: bool = False

    def decode(
        self,
        results: stx.SimulationResults,
        readout: CategoricalReadout,
        *,
        key: jax.Array | None = None,
        T: float | None = None,
    ) -> DecodedBatch[jax.Array]:
        """Decode final-timepoint argmax across categorical class species."""
        del T
        x_cat = _extract_categorical(results, readout)
        end = x_cat[:, -1, :, :]
        max_vals = jnp.max(end, axis=-1, keepdims=True)
        is_max = end == max_vals
        ties = jnp.sum(is_max, axis=-1) > 1

        if self.tie_policy == "first":
            assignments = jnp.argmax(end, axis=-1).astype(jnp.int32)
            valid: jax.Array | None = None
        elif self.tie_policy == "invalid":
            assignments = jnp.argmax(end, axis=-1).astype(jnp.int32)
            valid = ~jnp.any(ties, axis=1)
        else:
            if key is None:
                raise ValueError("key must be provided when tie_policy='random'")
            scores = jnp.where(
                is_max,
                jax.random.uniform(key, shape=end.shape),
                -1.0,
            )
            assignments = jnp.argmax(scores, axis=-1).astype(jnp.int32)
            valid = None

        replicate_ids = jnp.arange(x_cat.shape[0], dtype=jnp.int32)
        return DecodedBatch(
            assignments=assignments,
            replicate_ids=replicate_ids,
            valid=valid,
        )

    def __repr__(self) -> str:
        return f"FinalArgmaxDecoder(tie_policy={self.tie_policy!r})"


class FinalCategoricalRatioSoftDecoder(SoftDecoder[CategoricalReadout]):
    """Soft decoder normalizing final class species counts into simplex probabilities."""

    def __init__(self) -> None:
        self.name: str = "final_categorical_ratio"
        self.requires_trajectory: bool = False

    def decode_probs(
        self,
        results: stx.SimulationResults,
        readout: CategoricalReadout,
        *,
        T: float | None = None,
    ) -> jax.Array:
        """Compute normalized final-state class probabilities of shape ``(R, n_vars, k)``."""
        del T
        x_cat = _extract_categorical(results, readout)
        dtype = jnp.result_type(x_cat.dtype, jnp.float32)
        return _safe_simplex_ratio(x_cat[:, -1, :, :].astype(dtype))

    def __repr__(self) -> str:
        return "FinalCategoricalRatioSoftDecoder()"


class TailMeanCategoricalRatioSoftDecoder(SoftDecoder[CategoricalReadout]):
    """Soft decoder computing normalized tail-mean class counts over a tail grid."""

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
        self.name: str = "tail_mean_categorical_ratio"
        self.requires_trajectory: bool = True

    def decode_probs(
        self,
        results: stx.SimulationResults,
        readout: CategoricalReadout,
        *,
        T: float | None = None,
    ) -> jax.Array:
        """Interpolate over the tail window and compute normalized mean class ratios."""
        if not isinstance(readout, CategoricalReadout):
            raise TypeError(
                f"Expected a CategoricalReadout, got {type(readout).__name__}"
            )

        t_grid = _build_tail_grid(
            results,
            T=T,
            tail_fraction=self.tail_fraction,
            n_grid=self.n_grid,
        )
        interp = results.interpolate(t_grid, time_kernel_bw=self.time_kernel_bw)
        x_cat = _extract_categorical(interp, readout)
        dtype = jnp.result_type(x_cat.dtype, jnp.float32)
        mean_counts = jnp.mean(x_cat.astype(dtype), axis=-3)
        return _safe_simplex_ratio(mean_counts)

    def __repr__(self) -> str:
        return (
            "TailMeanCategoricalRatioSoftDecoder("
            f"tail_fraction={self.tail_fraction!r}, "
            f"n_grid={self.n_grid!r}, "
            f"time_kernel_bw={self.time_kernel_bw!r})"
        )


__all__ = [
    "CategoricalTiePolicy",
    "FinalArgmaxDecoder",
    "FinalCategoricalRatioSoftDecoder",
    "TailMeanCategoricalRatioSoftDecoder",
    "validate_categorical_tie_policy",
]
