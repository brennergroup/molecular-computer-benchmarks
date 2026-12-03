"""Problem contracts and benchmark problem implementations."""

from __future__ import annotations

from .base import (
    BenchmarkSuite,
    BinaryPairReadout,
    CategoricalReadout,
    DualRailReadout,
    OneHotReadout,
    Problem,
    ProblemInstance,
    ReadoutSpec,
    validate_dual_rail_readout,
    validate_edge_prob,
    validate_int_ge,
    validate_n_instances,
    validate_one_hot_readout,
    validate_undirected_edges,
)
from .graph_coloring import (
    GraphColoringInstance,
    GraphColoringProblem,
    generate_random_graph_coloring_instance,
    generate_random_graph_coloring_suite,
)
from .maxcut import (
    MaxCutInstance,
    MaxCutProblem,
    exact_max_cut_value,
    generate_random_maxcut_instance,
    generate_random_maxcut_suite,
)
from .sat3 import (
    SAT3Instance,
    SAT3Problem,
    SAT3Readout,
    generate_random_3sat_instance,
    generate_random_3sat_suite,
)
from .xorsat3 import (
    XORSAT3Instance,
    XORSAT3Problem,
    generate_random_3xorsat_instance,
    generate_random_3xorsat_suite,
)

__all__ = [
    "BenchmarkSuite",
    "BinaryPairReadout",
    "CategoricalReadout",
    "DualRailReadout",
    "GraphColoringInstance",
    "GraphColoringProblem",
    "MaxCutInstance",
    "MaxCutProblem",
    "OneHotReadout",
    "Problem",
    "ProblemInstance",
    "ReadoutSpec",
    "SAT3Instance",
    "SAT3Problem",
    "SAT3Readout",
    "XORSAT3Instance",
    "XORSAT3Problem",
    "exact_max_cut_value",
    "generate_random_3sat_instance",
    "generate_random_3sat_suite",
    "generate_random_3xorsat_instance",
    "generate_random_3xorsat_suite",
    "generate_random_graph_coloring_instance",
    "generate_random_graph_coloring_suite",
    "generate_random_maxcut_instance",
    "generate_random_maxcut_suite",
    "validate_dual_rail_readout",
    "validate_edge_prob",
    "validate_int_ge",
    "validate_n_instances",
    "validate_one_hot_readout",
    "validate_undirected_edges",
]
