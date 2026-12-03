"""Decoding abstract base classes, discretizers, baseline binary decoders, and registry."""

from __future__ import annotations

from .base import (
    BinaryPairReadout,
    CategoricalReadout,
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
from .categorical import (
    CategoricalTiePolicy,
    FinalArgmaxDecoder,
    FinalCategoricalRatioSoftDecoder,
    TailMeanCategoricalRatioSoftDecoder,
    validate_categorical_tie_policy,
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
    "CategoricalReadout",
    "CategoricalSampler",
    "CategoricalTiePolicy",
    "Decoder",
    "DecoderInfo",
    "Discretizer",
    "FinalArgmaxDecoder",
    "FinalCategoricalRatioSoftDecoder",
    "FinalMajorityDecoder",
    "FinalRatioSoftDecoder",
    "SoftDecoder",
    "SoftToHardDecoder",
    "TailMeanCategoricalRatioSoftDecoder",
    "TailMeanRatioSoftDecoder",
    "ThresholdDiscretizer",
    "TiePolicy",
    "list_decoders",
    "make_discretizer",
    "register_decoder",
    "resolve_binary_ties",
    "resolve_decoder",
    "validate_categorical_tie_policy",
    "validate_tie_policy",
]
