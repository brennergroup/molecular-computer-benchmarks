"""Built-in decoder registry and dynamic decoder/discretizer resolution."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from mcb.decoding.base import Decoder, Discretizer, SoftDecoder, SoftToHardDecoder
from mcb.decoding.binary import (
    FinalMajorityDecoder,
    FinalRatioSoftDecoder,
    TailMeanRatioSoftDecoder,
)
from mcb.decoding.categorical import (
    FinalArgmaxDecoder,
    FinalCategoricalRatioSoftDecoder,
    TailMeanCategoricalRatioSoftDecoder,
)
from mcb.decoding.discretizers import (
    ArgmaxDiscretizer,
    BernoulliSampler,
    CategoricalSampler,
    ThresholdDiscretizer,
    validate_tie_policy,
)
from mcb.submissions.base import load_symbol


@dataclass(frozen=True)
class DecoderInfo:
    """Metadata and factory entry for a registered decoder."""

    name: str
    kind: Literal["hard", "soft"]
    requires_trajectory: bool
    description: str
    factory: Callable[..., Any]
    default_discretizer: str = "threshold"


_DECODER_REGISTRY: dict[str, DecoderInfo] = {}


def register_decoder(
    name: str | DecoderInfo,
    kind: Literal["hard", "soft"] | None = None,
    requires_trajectory: bool | None = None,
    description: str = "",
    factory: Callable[..., Any] | None = None,
    *,
    default_discretizer: str = "threshold",
    overwrite: bool = False,
) -> DecoderInfo:
    """Register a decoder in the built-in registry."""
    if isinstance(name, DecoderInfo):
        info = name
    else:
        if not name:
            raise ValueError("Decoder name must be non-empty")
        if kind not in ("hard", "soft"):
            raise ValueError(
                f"Invalid decoder kind {kind!r}; expected 'hard' or 'soft'"
            )
        if requires_trajectory is None:
            raise ValueError("requires_trajectory must be specified")
        if not callable(factory):
            raise TypeError(
                f"Decoder factory must be callable, got {type(factory).__name__}"
            )
        info = DecoderInfo(
            name=name,
            kind=kind,
            requires_trajectory=bool(requires_trajectory),
            description=description,
            factory=factory,
            default_discretizer=default_discretizer,
        )

    if not overwrite and info.name in _DECODER_REGISTRY:
        raise ValueError(f"Decoder {info.name!r} is already registered")
    _DECODER_REGISTRY[info.name] = info
    return info


def list_decoders() -> list[DecoderInfo]:
    """Return metadata for all registered decoders."""
    return list(_DECODER_REGISTRY.values())


_BINARY_SOFT_DECODERS = (FinalRatioSoftDecoder, TailMeanRatioSoftDecoder)
_CATEGORICAL_SOFT_DECODERS = (
    FinalCategoricalRatioSoftDecoder,
    TailMeanCategoricalRatioSoftDecoder,
)
_BINARY_DISCRETIZERS = (ThresholdDiscretizer, BernoulliSampler)
_CATEGORICAL_DISCRETIZERS = (ArgmaxDiscretizer, CategoricalSampler)


def make_discretizer(
    name: str,
    *,
    threshold: float = 0.5,
    tie_policy: str | None = None,
    n_samples: int = 1,
) -> Discretizer[Any]:
    """Construct a built-in Discretizer by name."""
    if name == "threshold":
        resolved_tie = "false" if tie_policy is None else tie_policy
        return ThresholdDiscretizer(
            threshold=threshold,
            tie_policy=validate_tie_policy(resolved_tie),
        )
    if name in ("sample", "bernoulli"):
        return BernoulliSampler(n_samples=n_samples)
    if name == "argmax":
        return ArgmaxDiscretizer()
    if name == "categorical":
        return CategoricalSampler(n_samples=n_samples)
    raise ValueError(
        f"Unknown discretizer {name!r}; expected one of "
        "'threshold', 'sample', 'bernoulli', 'argmax', 'categorical'"
    )


def _instantiate_registered(info: DecoderInfo, *, tie_policy: str | None) -> Any:
    if tie_policy is not None:
        sig = inspect.signature(info.factory)
        params = sig.parameters
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if "tie_policy" in params or accepts_kwargs:
            return info.factory(tie_policy=tie_policy)
    return info.factory()


def resolve_decoder(
    spec: str,
    discretizer: str | None = None,
    *,
    threshold: float = 0.5,
    tie_policy: str | None = None,
    n_samples: int = 1,
) -> Decoder[Any, Any]:
    """Resolve a built-in decoder name or ``module/path:symbol`` into a hard Decoder."""
    if spec in _DECODER_REGISTRY:
        info = _DECODER_REGISTRY[spec]
        obj = _instantiate_registered(
            info,
            tie_policy=tie_policy,
        )
        default_discretizer = info.default_discretizer
    elif ":" in spec:
        loaded = load_symbol(spec)
        obj = loaded() if isinstance(loaded, type) else loaded
        default_discretizer = "threshold"
    else:
        raise ValueError(
            f"Unknown decoder {spec!r}; registered decoders: "
            f"{sorted(_DECODER_REGISTRY)}"
        )

    if isinstance(obj, SoftDecoder) and not isinstance(obj, Decoder):
        disc = make_discretizer(
            discretizer or default_discretizer,
            threshold=threshold,
            tie_policy=tie_policy,
            n_samples=n_samples,
        )
        if isinstance(obj, _BINARY_SOFT_DECODERS) and isinstance(
            disc, _CATEGORICAL_DISCRETIZERS
        ):
            raise ValueError(  # noqa: TRY004
                f"Binary soft decoder {obj.name!r} cannot be combined with "
                f"categorical discretizer {disc.name!r}"
            )
        if isinstance(obj, _CATEGORICAL_SOFT_DECODERS) and isinstance(
            disc, _BINARY_DISCRETIZERS
        ):
            raise ValueError(  # noqa: TRY004
                f"Categorical soft decoder {obj.name!r} cannot be combined with "
                f"binary discretizer {disc.name!r}"
            )
        return SoftToHardDecoder(obj, disc)

    if isinstance(obj, Decoder):
        dec_name = getattr(obj, "name", None)
        if not isinstance(dec_name, str) or not dec_name.strip():
            raise ValueError(
                f"Decoder {spec!r} ({type(obj).__name__}) must define a "
                f"non-empty string 'name', got {dec_name!r}"
            )
        req_traj = getattr(obj, "requires_trajectory", None)
        if not isinstance(req_traj, bool):
            raise TypeError(
                f"Decoder {spec!r} ({type(obj).__name__}).requires_trajectory "
                f"must be a bool, got {type(req_traj).__name__}"
            )
        if discretizer is not None:
            raise ValueError(
                f"Cannot combine a discretizer ({discretizer!r}) with hard decoder {spec!r}"
            )
        return obj

    raise TypeError(
        f"Resolved decoder {spec!r} ({type(obj).__name__}) must subclass "
        "Decoder or SoftDecoder"
    )


register_decoder(
    name="final_majority",
    kind="hard",
    requires_trajectory=False,
    description="Hard decoder comparing final true vs. false species counts.",
    factory=FinalMajorityDecoder,
)
register_decoder(
    name="final_ratio",
    kind="soft",
    requires_trajectory=False,
    description="Soft decoder using final true / (true + false) species ratios.",
    factory=FinalRatioSoftDecoder,
)
register_decoder(
    name="tail_mean_ratio",
    kind="soft",
    requires_trajectory=True,
    description="Soft decoder computing tail-mean true / (true + false) count ratios.",
    factory=TailMeanRatioSoftDecoder,
)
register_decoder(
    name="final_argmax",
    kind="hard",
    requires_trajectory=False,
    description="Hard decoder taking argmax over final categorical class counts.",
    factory=FinalArgmaxDecoder,
)
register_decoder(
    name="final_categorical_ratio",
    kind="soft",
    requires_trajectory=False,
    description="Soft decoder normalizing final categorical class species counts.",
    factory=FinalCategoricalRatioSoftDecoder,
    default_discretizer="argmax",
)
register_decoder(
    name="tail_mean_categorical_ratio",
    kind="soft",
    requires_trajectory=True,
    description="Soft decoder normalizing tail-mean categorical class species counts.",
    factory=TailMeanCategoricalRatioSoftDecoder,
    default_discretizer="argmax",
)


__all__ = [
    "DecoderInfo",
    "list_decoders",
    "make_discretizer",
    "register_decoder",
    "resolve_decoder",
]
