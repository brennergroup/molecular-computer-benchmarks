"""Tests for Graph k-Coloring problem generation, validation, and evaluation."""

from __future__ import annotations

import jax
import numpy as np
import pytest

import mcb
from mcb.decoding.categorical import (
    FinalArgmaxDecoder,
    FinalCategoricalRatioSoftDecoder,
)
from mcb.decoding.discretizers import CategoricalSampler
from mcb.problems.base import OneHotReadout
from mcb.problems.graph_coloring import (
    GraphColoringInstance,
    GraphColoringProblem,
    generate_random_graph_coloring_instance,
    generate_random_graph_coloring_suite,
)
from mcb.types import SimConfig
from tests.fixtures_submissions import ToyMassActionColoringCompiler


class TestGraphColoringGeneratorAndInstance:
    """Tests for GraphColoringInstance invariants and planted/unplanted generators."""

    def test_planted_instance_is_colorable_and_deterministic(self) -> None:
        inst1 = generate_random_graph_coloring_instance(
            n_vars=6,
            n_colors=3,
            edge_prob=0.8,
            rng=np.random.default_rng(42),
            instance_id="gc_1",
            planted=True,
        )
        inst2 = generate_random_graph_coloring_instance(
            n_vars=6,
            n_colors=3,
            edge_prob=0.8,
            rng=np.random.default_rng(42),
            instance_id="gc_1",
            planted=True,
        )
        assert np.array_equal(inst1.edges, inst2.edges)
        assert inst1.edges.dtype == np.int32
        assert inst1.edges.flags.writeable is False

        # Brute-force check that a valid 3-coloring exists
        problem = GraphColoringProblem()
        codes = np.arange(3**6, dtype=np.int32)
        all_assigns = np.column_stack([(codes // (3**i)) % 3 for i in range(6)])
        ev = problem.evaluate_batch(inst1, all_assigns)
        assert bool(np.any(np.asarray(ev.is_solved)))

    def test_suite_defaults_avg_degree_clamping_and_validation_errors(self) -> None:
        s_def = generate_random_graph_coloring_suite(n_vars=6, n_instances=3, seed=9)
        assert s_def.problem_name == "graph_coloring"
        assert s_def.name == "random_3col_n6_d3.5_unplanted"
        assert s_def.metadata["avg_degree"] == 3.5
        assert s_def.metadata["edge_prob"] is None
        assert s_def.metadata["planted"] is False

        # Clamping when avg_degree > n_vars - 1 produces complete graph cleanly
        inst_small = generate_random_graph_coloring_instance(
            n_vars=3,
            n_colors=3,
            rng=np.random.default_rng(0),
            instance_id="small_clamp",
            avg_degree=3.5,
        )
        assert inst_small.n_edges == 3

        # avg_degree=0.0 yields 0 edges
        inst_zero = generate_random_graph_coloring_instance(
            n_vars=5,
            n_colors=3,
            rng=np.random.default_rng(0),
            instance_id="zero_deg",
            avg_degree=0.0,
        )
        assert inst_zero.n_edges == 0

        # Planted with avg_degree guarantees colorability
        inst_planted = generate_random_graph_coloring_instance(
            n_vars=6,
            n_colors=3,
            rng=np.random.default_rng(11),
            instance_id="planted_deg",
            avg_degree=5.0,
            planted=True,
        )
        problem = GraphColoringProblem()
        codes = np.arange(3**6, dtype=np.int32)
        all_assigns = np.column_stack([(codes // (3**i)) % 3 for i in range(6)])
        ev = problem.evaluate_batch(inst_planted, all_assigns)
        assert bool(np.any(np.asarray(ev.is_solved)))

        # Explicit edge_prob override remains deterministic
        s1 = generate_random_graph_coloring_suite(
            n_vars=5, n_colors=3, edge_prob=0.5, n_instances=3, seed=9, planted=False
        )
        s2 = generate_random_graph_coloring_suite(
            n_vars=5, n_colors=3, edge_prob=0.5, n_instances=3, seed=9, planted=False
        )
        assert s1.name == s2.name
        assert s1.metadata["avg_degree"] is None
        assert s1.metadata["edge_prob"] == 0.5
        assert s1.metadata["planted"] is False
        for a, b in zip(s1.instances, s2.instances, strict=True):
            assert np.array_equal(a.edges, b.edges)

        with pytest.raises(ValueError, match="at most one"):
            generate_random_graph_coloring_instance(
                n_vars=5,
                n_colors=3,
                rng=np.random.default_rng(0),
                instance_id="both",
                avg_degree=3.0,
                edge_prob=0.5,
            )
        with pytest.raises(ValueError, match="at most one"):
            generate_random_graph_coloring_suite(
                n_vars=5, avg_degree=3.0, edge_prob=0.5
            )

        for bad_deg in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="avg_degree"):
                generate_random_graph_coloring_instance(
                    n_vars=5,
                    n_colors=3,
                    rng=np.random.default_rng(0),
                    instance_id="bad_deg",
                    avg_degree=bad_deg,
                )
        with pytest.raises(TypeError, match="avg_degree"):
            generate_random_graph_coloring_instance(
                n_vars=5,
                n_colors=3,
                rng=np.random.default_rng(0),
                instance_id="bool_deg",
                avg_degree=True,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="planted"):
            generate_random_graph_coloring_suite(
                n_vars=4,
                planted="yes",  # type: ignore[arg-type]
            )

        with pytest.raises(ValueError, match="n_colors"):
            GraphColoringInstance(
                "bad_c", n_vars=3, n_colors=1, edges=np.empty((0, 2), dtype=np.int32)
            )
        with pytest.raises(ValueError, match="self-loops"):
            GraphColoringInstance(
                "loop", n_vars=3, n_colors=3, edges=np.array([[0, 0]], dtype=np.int32)
            )
        with pytest.raises(ValueError, match="instance_id"):
            GraphColoringInstance(
                "", n_vars=3, n_colors=3, edges=np.empty((0, 2), dtype=np.int32)
            )
        with pytest.raises(TypeError, match="seed"):
            generate_random_graph_coloring_suite(n_vars=4, seed=True)  # type: ignore[arg-type]


class TestGraphColoringProblemEvaluation:
    """Tests for GraphColoringProblem evaluation, readout checks, and pipeline."""

    def test_evaluate_batch_proper_conflicts_errors_and_jit(self) -> None:
        # Triangle K3 with 3 colors
        inst = GraphColoringInstance(
            instance_id="k3_col",
            n_vars=3,
            n_colors=3,
            edges=np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int32),
        )
        problem = GraphColoringProblem()
        assigns = np.array(
            [
                [0, 1, 2],  # 3/3 proper, 0 conflicts
                [0, 0, 1],  # (0,1) conflict -> 2/3 proper, 1 conflict
                [2, 2, 2],  # all same -> 0/3 proper, 3 conflicts
            ],
            dtype=np.int32,
        )
        res = problem.evaluate_batch(inst, assigns)
        assert np.array_equal(res.is_solved, np.array([True, False, False]))
        assert np.allclose(res.score, np.array([1.0, 2.0 / 3.0, 0.0]))
        assert np.array_equal(res.extra["proper_edges"], np.array([3, 2, 0]))
        assert np.array_equal(res.extra["conflicts"], np.array([0, 1, 3]))

        res_jit = jax.jit(lambda a: problem.evaluate_batch(inst, a))(assigns)
        assert np.array_equal(res_jit.is_solved, res.is_solved)
        assert np.allclose(res_jit.score, res.score)

        # Reject bool, float, and out-of-range integer assignments
        with pytest.raises(ValueError, match="integer dtype"):
            problem.evaluate_batch(inst, np.array([[True, False, True]], dtype=bool))
        with pytest.raises(ValueError, match="integer dtype"):
            problem.evaluate_batch(inst, np.array([[0.0, 1.0, 2.0]], dtype=np.float32))
        with pytest.raises(ValueError, match="0 <= c < 3"):
            problem.evaluate_batch(inst, np.array([[0, 1, 3]], dtype=np.int32))
        with pytest.raises(ValueError, match="0 <= c < 3"):
            problem.evaluate_batch(inst, np.array([[-1, 1, 2]], dtype=np.int32))

        # Empty batch & zero edges
        empty_res = problem.evaluate_batch(inst, np.empty((0, 3), dtype=np.int32))
        assert empty_res.is_solved.shape == (0,)
        assert empty_res.score.shape == (0,)
        assert empty_res.extra["conflicts"].shape == (0,)

        zero_inst = GraphColoringInstance(
            "gc_empty", 3, 3, np.empty((0, 2), dtype=np.int32)
        )
        zero_res = problem.evaluate_batch(zero_inst, assigns[:2])
        assert np.array_equal(zero_res.is_solved, np.array([True, True]))
        assert np.allclose(zero_res.score, np.array([1.0, 1.0]))

    def test_validate_readout_errors(self) -> None:
        inst = GraphColoringInstance(
            "ro_check", 2, 3, np.array([[0, 1]], dtype=np.int32)
        )
        sys_ok = ToyMassActionColoringCompiler().build(inst)
        problem = GraphColoringProblem()
        problem.validate_readout(sys_ok.readout, sys_ok.network, inst)

        with pytest.raises(ValueError, match="Expected OneHotReadout"):
            problem.validate_readout("bad", sys_ok.network, inst)
        with pytest.raises(ValueError, match="length 3"):
            problem.validate_readout(
                OneHotReadout((("v0_c0", "v0_c1"), ("v1_c0", "v1_c1"))),
                sys_ok.network,
                inst,
            )
        with pytest.raises(ValueError, match="Duplicate readout species"):
            problem.validate_readout(
                OneHotReadout(
                    (("v0_c0", "v0_c1", "v0_c2"), ("v0_c0", "v1_c1", "v1_c2"))
                ),
                sys_ok.network,
                inst,
            )

    def test_end_to_end_evaluate_submission_hard_and_soft(self) -> None:
        suite = generate_random_graph_coloring_suite(
            n_vars=4, n_colors=3, edge_prob=0.5, n_instances=2, seed=0
        )
        reports = mcb.evaluate_submission(
            submission=ToyMassActionColoringCompiler(),
            problem=GraphColoringProblem(),
            suite=suite,
            decoder={
                "argmax": FinalArgmaxDecoder(),
                "cat_sample": FinalCategoricalRatioSoftDecoder().with_discretizer(
                    CategoricalSampler(n_samples=2)
                ),
            },
            sim_config=SimConfig(T=2.0, max_steps=100, n_replicates=4, sim_seed=0),
        )
        assert reports["argmax"].problem_name == "graph_coloring"
        assert reports["argmax"].summary["n_instances"] == 2
        assert reports["cat_sample"].instance_reports[0].n_assignments == 8
