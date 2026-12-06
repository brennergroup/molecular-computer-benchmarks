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
    validate_one_hot_readout,
)
from .graph_coloring import (
    GraphColoringInstance,
    GraphColoringProblem,
    generate_random_graph_coloring_instance,
    generate_random_graph_coloring_suite,
)
from .hamiltonian_path import (
    HamiltonianPathInstance,
    HamiltonianPathProblem,
    generate_random_hamiltonian_path_instance,
    generate_random_hamiltonian_path_suite,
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
from .subgraph_iso import (
    SubgraphIsoInstance,
    SubgraphIsoProblem,
    generate_random_subgraph_iso_instance,
    generate_random_subgraph_iso_suite,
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
    "HamiltonianPathInstance",
    "HamiltonianPathProblem",
    "MaxCutInstance",
    "MaxCutProblem",
    "OneHotReadout",
    "Problem",
    "ProblemInstance",
    "ReadoutSpec",
    "SAT3Instance",
    "SAT3Problem",
    "SAT3Readout",
    "SubgraphIsoInstance",
    "SubgraphIsoProblem",
    "XORSAT3Instance",
    "XORSAT3Problem",
    "exact_max_cut_value",
    "generate_random_3sat_instance",
    "generate_random_3sat_suite",
    "generate_random_3xorsat_instance",
    "generate_random_3xorsat_suite",
    "generate_random_graph_coloring_instance",
    "generate_random_graph_coloring_suite",
    "generate_random_hamiltonian_path_instance",
    "generate_random_hamiltonian_path_suite",
    "generate_random_maxcut_instance",
    "generate_random_maxcut_suite",
    "generate_random_subgraph_iso_instance",
    "generate_random_subgraph_iso_suite",
    "validate_dual_rail_readout",
    "validate_one_hot_readout",
]
