"""Discretizers converting soft probability arrays into hard assignments."""

from __future__ import annotations

import math
from typing import Literal, cast

import numpy as np

TiePolicy = Literal["false", "true", "random", "invalid"]
_VALID_TIE_POLICIES: tuple[str, ...] = ("false", "true", "random", "invalid")


def validate_tie_policy(tie_policy: str) -> TiePolicy:
    """Validate that ``tie_policy`` is one of the supported tie-breaking modes."""
    if tie_policy not in _VALID_TIE_POLICIES:
        raise ValueError(
            f"Invalid tie_policy {tie_policy!r}; expected one of {_VALID_TIE_POLICIES}"
        )
    return cast(TiePolicy, tie_policy)


def resolve_binary_ties(
    base_true: np.ndarray,
    ties: np.ndarray,
    tie_policy: TiePolicy,
    rng: np.random.Generator | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply a tie-breaking policy to boolean decisions and exact-tie masks.

    Args:
        base_true: Boolean array of shape ``(n_assignments, n_vars)`` where strict
            inequality favors ``True``.
        ties: Boolean array of shape ``(n_assignments, n_vars)`` indicating exact ties.
        tie_policy: How to resolve exact ties (``"false"``, ``"true"``, ``"random"``,
            or ``"invalid"``).
        rng: Random generator required when ``tie_policy == "random"``.

    Returns:
        ``(assignments, valid)`` where ``assignments`` is a boolean array of shape
        ``(n_assignments, n_vars)`` and ``valid`` is either ``None`` or a boolean
        array of shape ``(n_assignments,)``.
    """
    policy = validate_tie_policy(tie_policy)
    if policy == "random" and rng is None:
        raise ValueError("rng must be provided when tie_policy='random'")

    base = np.asarray(base_true, dtype=bool)
    tie_mask = np.asarray(ties, dtype=bool)

    if policy == "false":
        return base & ~tie_mask, None
    if policy == "true":
        return base | tie_mask, None
    if policy == "random":
        assert rng is not None
        assignments = base.copy()
        n_ties = int(np.count_nonzero(tie_mask))
        if n_ties > 0:
            assignments[tie_mask] = rng.random(n_ties) < 0.5
        return assignments, None
    # policy == "invalid"
    assignments = base & ~tie_mask
    valid = ~np.any(tie_mask, axis=1)
    return assignments, valid


def _validate_n_samples(n_samples: int) -> int:
    if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)):
        raise TypeError(f"n_samples must be an integer >= 1, got {n_samples!r}")
    value = int(n_samples)
    if value < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples!r}")
    return value


class ThresholdDiscretizer:
    """Convert binary variable probabilities into booleans via thresholding."""

    def __init__(
        self,
        threshold: float = 0.5,
        tie_policy: TiePolicy = "false",
    ) -> None:
        if isinstance(threshold, bool) or not isinstance(
            threshold, (int, float, np.floating, np.integer)
        ):
            raise TypeError(f"threshold must be a real number, got {threshold!r}")
        thresh = float(threshold)
        if not (math.isfinite(thresh) and 0.0 <= thresh <= 1.0):
            raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold!r}")
        self.threshold: float = thresh
        self.tie_policy: TiePolicy = validate_tie_policy(tie_policy)
        self.name: str = "threshold"

    def discretize(
        self,
        probs: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Threshold ``(R, n_vars)`` or ``(n_vars,)`` probabilities into booleans."""
        arr = np.asarray(probs, dtype=np.float64)
        if not np.all(np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0)):
            raise ValueError(
                "ThresholdDiscretizer probs must be finite and in [0.0, 1.0]"
            )
        if arr.ndim == 1:
            arr = arr[None, :]
            replicate_ids: np.ndarray | None = None
        elif arr.ndim == 2:
            replicate_ids = np.arange(arr.shape[0])
        else:
            raise ValueError(
                f"ThresholdDiscretizer expects 1D or 2D probs, got shape {arr.shape}"
            )

        base_true = arr > self.threshold
        ties = arr == self.threshold
        assignments, valid = resolve_binary_ties(base_true, ties, self.tie_policy, rng)
        return assignments, replicate_ids, valid

    def __repr__(self) -> str:
        return (
            f"ThresholdDiscretizer(threshold={self.threshold!r}, "
            f"tie_policy={self.tie_policy!r})"
        )


class BernoulliSampler:
    """Sample binary assignments independently from per-variable probabilities."""

    def __init__(self, n_samples: int = 1) -> None:
        self.n_samples: int = _validate_n_samples(n_samples)
        self.name: str = "sample"

    def discretize(
        self,
        probs: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Draw ``n_samples`` independent Bernoulli samples per probability vector."""
        if rng is None:
            raise ValueError("rng must be provided for BernoulliSampler")

        arr = np.asarray(probs, dtype=np.float64)
        if not np.all(np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0)):
            raise ValueError("BernoulliSampler probs must be finite and in [0.0, 1.0]")
        if arr.ndim == 1:
            n_vars = arr.shape[0]
            draws = rng.random((self.n_samples, n_vars)) < arr[None, :]
            return draws.astype(bool, copy=False), None, None
        if arr.ndim == 2:
            n_replicates, n_vars = arr.shape
            draws = rng.random((n_replicates, self.n_samples, n_vars)) < arr[:, None, :]
            assignments = draws.reshape(n_replicates * self.n_samples, n_vars).astype(
                bool, copy=False
            )
            replicate_ids = np.repeat(np.arange(n_replicates), self.n_samples)
            return assignments, replicate_ids, None

        raise ValueError(
            f"BernoulliSampler expects 1D or 2D probs, got shape {arr.shape}"
        )

    def __repr__(self) -> str:
        return f"BernoulliSampler(n_samples={self.n_samples!r})"


class ArgmaxDiscretizer:
    """Select the highest-probability class index along the last axis."""

    def __init__(self) -> None:
        self.name: str = "argmax"

    def discretize(
        self,
        probs: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Take argmax over ``(R, n_vars, k)`` or ``(n_vars, k)`` probabilities."""
        del rng
        arr = np.asarray(probs, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None, :, :]
            replicate_ids: np.ndarray | None = None
        elif arr.ndim == 3:
            replicate_ids = np.arange(arr.shape[0])
        else:
            raise ValueError(
                f"ArgmaxDiscretizer expects 2D or 3D probs, got shape {arr.shape}"
            )

        if arr.shape[-1] < 1:
            raise ValueError(
                f"Last axis size must be >= 1 for ArgmaxDiscretizer, got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("ArgmaxDiscretizer probs must be finite")
        assignments = np.argmax(arr, axis=-1).astype(np.int64, copy=False)
        return assignments, replicate_ids, None

    def __repr__(self) -> str:
        return "ArgmaxDiscretizer()"


class CategoricalSampler:
    """Sample categorical class indices along the last axis."""

    def __init__(self, n_samples: int = 1) -> None:
        self.n_samples: int = _validate_n_samples(n_samples)
        self.name: str = "categorical"

    def discretize(
        self,
        probs: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Sample ``n_samples`` categorical indices per ``(R, n_vars, k)`` or ``(n_vars, k)``."""
        if rng is None:
            raise ValueError("rng must be provided for CategoricalSampler")

        arr = np.asarray(probs, dtype=np.float64)
        if arr.ndim == 2:
            is_batched = False
            arr = arr[None, :, :]
        elif arr.ndim == 3:
            is_batched = True
        else:
            raise ValueError(
                f"CategoricalSampler expects 2D or 3D probs, got shape {arr.shape}"
            )

        n_replicates, n_vars, n_classes = arr.shape
        if n_classes < 1:
            raise ValueError(
                f"Last axis size must be >= 1 for CategoricalSampler, got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("CategoricalSampler probs must be finite and non-negative")

        totals = np.sum(arr, axis=-1, keepdims=True)
        norm_probs = np.where(
            totals > 0.0,
            arr / np.where(totals > 0.0, totals, 1.0),
            1.0 / n_classes,
        )
        cdf = np.cumsum(norm_probs, axis=-1)
        cdf[..., -1] = 1.0

        u = rng.random((n_replicates, self.n_samples, n_vars, 1))
        draws = np.argmax(u < cdf[:, None, :, :], axis=-1).astype(np.int64, copy=False)
        assignments = draws.reshape(n_replicates * self.n_samples, n_vars)
        replicate_ids = (
            np.repeat(np.arange(n_replicates), self.n_samples) if is_batched else None
        )
        return assignments, replicate_ids, None

    def __repr__(self) -> str:
        return f"CategoricalSampler(n_samples={self.n_samples!r})"


__all__ = [
    "ArgmaxDiscretizer",
    "BernoulliSampler",
    "CategoricalSampler",
    "ThresholdDiscretizer",
    "TiePolicy",
    "resolve_binary_ties",
    "validate_tie_policy",
]
