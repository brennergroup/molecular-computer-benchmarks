"""Decoding abstract base classes, discretizers, baseline binary decoders, and registry."""

from __future__ import annotations

from .base import (
    BinaryPairReadout,
    Decoder,
    Discretizer,
    SoftDecoder,
    SoftToHardDecoder,
)
from .binary import (
    FinalMajorityDecoder,
    FinalRatioSoftDecoder,
    TailMeanRatioSoftDecoder,
)
from .discretizers import (
    ArgmaxDiscretizer,
    BernoulliSampler,
    CategoricalSampler,
    ThresholdDiscretizer,
    TiePolicy,
    resolve_binary_ties,
    validate_tie_policy,
)
from .registry import (
    DecoderInfo,
    list_decoders,
    make_discretizer,
    register_decoder,
    resolve_decoder,
)

__all__ = [
    "ArgmaxDiscretizer",
    "BernoulliSampler",
    "BinaryPairReadout",
    "CategoricalSampler",
    "Decoder",
    "DecoderInfo",
    "Discretizer",
    "FinalMajorityDecoder",
    "FinalRatioSoftDecoder",
    "SoftDecoder",
    "SoftToHardDecoder",
    "TailMeanRatioSoftDecoder",
    "ThresholdDiscretizer",
    "TiePolicy",
    "list_decoders",
    "make_discretizer",
    "register_decoder",
    "resolve_binary_ties",
    "resolve_decoder",
    "validate_tie_policy",
]
