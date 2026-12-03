"""Shared pytest fixtures for mcb unit and integration tests."""

from __future__ import annotations

import numpy as np
import pytest

from mcb.problems.base import BenchmarkSuite
from mcb.problems.sat3 import SAT3Instance, SAT3Problem, generate_random_3sat_suite
from tests.fixtures_submissions import (
    DeadNetworkSATCompiler,
    ToyCustomKineticsSATCompiler,
    ToyMassActionSATCompiler,
)


@pytest.fixture
def sat3_problem() -> SAT3Problem:
    """Return a SAT3Problem instance."""
    return SAT3Problem()


@pytest.fixture
def small_sat3_instance() -> SAT3Instance:
    """Return a deterministic small satisfiable 3-SAT instance with 3 variables."""
    clauses = np.array([[1, 2, 3], [-1, 2, -3], [1, -2, 3]], dtype=np.int32)
    return SAT3Instance(instance_id="small_sat3", n_vars=3, clauses=clauses)


@pytest.fixture
def small_sat3_suite() -> BenchmarkSuite[SAT3Instance]:
    """Return a small deterministic 3-SAT suite for fast tests."""
    return generate_random_3sat_suite(
        n_vars=4,
        alpha=2.0,
        n_instances=2,
        seed=42,
        name="small_test_suite",
    )


@pytest.fixture
def toy_mass_action_compiler() -> ToyMassActionSATCompiler:
    """Return an unbiased reversible MassAction toy compiler."""
    return ToyMassActionSATCompiler()


@pytest.fixture
def biased_true_compiler() -> ToyMassActionSATCompiler:
    """Return a MassAction toy compiler strongly biased toward True."""
    return ToyMassActionSATCompiler(
        k_true=10.0,
        k_false=0.0,
        init_true=20.0,
        init_false=0.0,
        name="biased_true",
    )


@pytest.fixture
def toy_custom_kinetics_compiler() -> ToyCustomKineticsSATCompiler:
    """Return a custom saturating kinetics toy compiler."""
    return ToyCustomKineticsSATCompiler()


@pytest.fixture
def dead_network_compiler() -> DeadNetworkSATCompiler:
    """Return a zero-propensity dead network compiler."""
    return DeadNetworkSATCompiler()
