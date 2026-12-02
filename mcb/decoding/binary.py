"""Baseline decoders operating on generic BinaryPairReadout trajectories."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import stochastix as stx

from mcb.decoding.base import BinaryPairReadout
from mcb.decoding.discretizers import (
    TiePolicy,
    resolve_binary_ties,
    validate_tie_policy,
)
from mcb.types import DecodedBatch


def _extract_pair(
    results: stx.SimulationResults,
    readout: BinaryPairReadout,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate ``readout`` and extract batched ``(x_true, x_false)`` arrays."""
    if not isinstance(readout, BinaryPairReadout):
        raise TypeError(f"Expected a BinaryPairReadout, got {type(readout).__name__}")

    x_t, x_f = readout.extract(results)
    x_t_arr = np.asarray(x_t)
    x_f_arr = np.asarray(x_f)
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


class FinalMajorityDecoder:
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
        rng: np.random.Generator | None = None,
        T: float | None = None,
    ) -> DecodedBatch[np.ndarray]:
        """Decode final-timepoint majority vote across paired species."""
        del T
        x_t, x_f = _extract_pair(results, readout)
        t_end = x_t[:, -1, :]
        f_end = x_f[:, -1, :]
        base_true = t_end > f_end
        ties = t_end == f_end
        assignments, valid = resolve_binary_ties(base_true, ties, self.tie_policy, rng)
        replicate_ids = np.arange(x_t.shape[0])
        return DecodedBatch(
            assignments=assignments,
            replicate_ids=replicate_ids,
            valid=valid,
        )

    def __repr__(self) -> str:
        return f"FinalMajorityDecoder(tie_policy={self.tie_policy!r})"


class FinalRatioSoftDecoder:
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
    ) -> np.ndarray:
        """Compute final-state true-to-total ratios per replicate and variable."""
        del T
        x_t, x_f = _extract_pair(results, readout)
        t_end = x_t[:, -1, :].astype(np.float64)
        f_end = x_f[:, -1, :].astype(np.float64)
        total = t_end + f_end
        return np.where(total > 0.0, t_end / np.where(total > 0.0, total, 1.0), 0.5)

    def __repr__(self) -> str:
        return "FinalRatioSoftDecoder()"


class TailMeanRatioSoftDecoder:
    """Soft decoder computing ``mean(x_T) / (mean(x_T) + mean(x_F))`` over a tail grid."""

    def __init__(self, tail_fraction: float = 0.2, n_grid: int = 20) -> None:
        if isinstance(tail_fraction, bool) or not isinstance(
            tail_fraction, (int, float, np.floating, np.integer)
        ):
            raise TypeError(
                f"tail_fraction must be a real number, got {tail_fraction!r}"
            )
        frac = float(tail_fraction)
        if not (math.isfinite(frac) and 0.0 < frac <= 1.0):
            raise ValueError(
                f"tail_fraction must be in (0.0, 1.0], got {tail_fraction!r}"
            )
        if isinstance(n_grid, bool) or not isinstance(n_grid, (int, np.integer)):
            raise TypeError(f"n_grid must be an integer >= 2, got {n_grid!r}")
        grid_size = int(n_grid)
        if grid_size < 2:
            raise ValueError(f"n_grid must be >= 2, got {n_grid!r}")

        self.tail_fraction: float = frac
        self.n_grid: int = grid_size
        self.name: str = "tail_mean_ratio"
        self.requires_trajectory: bool = True

    def decode_probs(
        self,
        results: stx.SimulationResults,
        readout: BinaryPairReadout,
        *,
        T: float | None = None,
    ) -> np.ndarray:
        """Interpolate over the tail window and compute mean true-to-total ratios."""
        if not isinstance(readout, BinaryPairReadout):
            raise TypeError(
                f"Expected a BinaryPairReadout, got {type(readout).__name__}"
            )

        if T is not None:
            if isinstance(T, bool) or not (
                isinstance(T, (int, float, np.integer, np.floating))
                and math.isfinite(float(T))
                and float(T) >= 0.0
            ):
                raise ValueError(f"T must be finite and >= 0, got {T!r}")
            t_end = float(T)
        else:
            t_end = float(jnp.max(results.t[..., -1]))
            if not (math.isfinite(t_end) and t_end >= 0.0):
                raise ValueError(
                    f"Simulation final time must be finite and >= 0, got {t_end!r}"
                )
        t_start = (1.0 - self.tail_fraction) * t_end
        t_grid = jnp.linspace(t_start, t_end, self.n_grid)
        # stochastix requires time_kernel_bw=0 whenever save_propensities=False.
        interp = results.interpolate(t_grid, time_kernel_bw=0)
        x_t, x_f = _extract_pair(interp, readout)
        mean_t = np.mean(x_t, axis=-2, dtype=np.float64)
        mean_f = np.mean(x_f, axis=-2, dtype=np.float64)
        total = mean_t + mean_f
        return np.where(total > 0.0, mean_t / np.where(total > 0.0, total, 1.0), 0.5)

    def __repr__(self) -> str:
        return (
            f"TailMeanRatioSoftDecoder(tail_fraction={self.tail_fraction!r}, "
            f"n_grid={self.n_grid!r})"
        )


__all__ = [
    "FinalMajorityDecoder",
    "FinalRatioSoftDecoder",
    "TailMeanRatioSoftDecoder",
]
