"""Tests for Graph Max-Cut problem generation, exact solver, and evaluation."""

from __future__ import annotations

import jax
import numpy as np
import pytest

import mcb
from mcb.problems.maxcut import (
    MaxCutInstance,
    MaxCutProblem,
    exact_max_cut_value,
    generate_random_maxcut_instance,
    generate_random_maxcut_suite,
)
from mcb.types import SimConfig
from tests.fixtures_submissions import ToyMassActionDualRailCompiler


class TestMaxCutInstanceAndExactSolver:
    """Tests for MaxCutInstance validation, edge canonicalization, and exact solver."""

    def test_exact_max_cut_known_graphs(self) -> None:
        # Triangle K3: unweighted max cut = 2.0
        k3_edges = np.array([[2, 0], [1, 0], [1, 2]], dtype=np.int32)
        inst_k3 = MaxCutInstance(instance_id="k3", n_vars=3, edges=k3_edges)
        assert np.array_equal(
            inst_k3.edges, np.array([[0, 2], [0, 1], [1, 2]], dtype=np.int32)
        )
        assert inst_k3.edges.flags.writeable is False
        assert inst_k3.weights is not None
        assert inst_k3.weights.flags.writeable is False
        assert exact_max_cut_value(3, inst_k3.edges) == pytest.approx(2.0)

        # Complete bipartite K_{2,2} (4-cycle): max cut = 4.0
        c4_edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int32)
        assert exact_max_cut_value(4, c4_edges) == pytest.approx(4.0)

        # Weighted K3 with weights [1.0, 2.5, 3.5] -> best cut is 2.5 + 3.5 = 6.0
        w = np.array([1.0, 2.5, 3.5], dtype=np.float32)
        assert exact_max_cut_value(
            3, np.array([[0, 1], [0, 2], [1, 2]]), w
        ) == pytest.approx(6.0)

        # Empty graph
        assert exact_max_cut_value(4, np.empty((0, 2), dtype=np.int32)) == 0.0

    def test_instance_and_generator_validation(self) -> None:
        with pytest.raises(ValueError, match="self-loops"):
            MaxCutInstance("loop", 3, np.array([[1, 1]], dtype=np.int32))
        with pytest.raises(ValueError, match="duplicate"):
            MaxCutInstance("dup", 3, np.array([[0, 1], [1, 0]], dtype=np.int32))
        with pytest.raises(ValueError, match="0 <= v"):
            MaxCutInstance("oob", 3, np.array([[0, 3]], dtype=np.int32))
        with pytest.raises(ValueError, match="> 0.0"):
            MaxCutInstance(
                "neg_w",
                3,
                np.array([[0, 1]], dtype=np.int32),
                weights=np.array([0.0], dtype=np.float32),
            )
        with pytest.raises(ValueError, match="optimal_cut"):
            MaxCutInstance(
                "bad_opt",
                3,
                np.array([[0, 1]], dtype=np.int32),
                optimal_cut=5.0,
            )
        with pytest.raises(ValueError, match="optimal_cut"):
            MaxCutInstance(
                "zero_opt_nonempty",
                3,
                np.array([[0, 1]], dtype=np.int32),
                optimal_cut=0.0,
            )
        with pytest.raises(ValueError, match="optimal_cut"):
            MaxCutInstance(
                "nonzero_opt_empty",
                3,
                np.empty((0, 2), dtype=np.int32),
                optimal_cut=1.0,
            )
        with pytest.raises(ValueError, match="compute_optimal=False"):
            exact_max_cut_value(21, np.array([[0, 1]], dtype=np.int32))

        inst_no_opt = generate_random_maxcut_instance(
            n_vars=22,
            edge_prob=0.2,
            rng=np.random.default_rng(0),
            instance_id="large",
            compute_optimal=False,
        )
        assert inst_no_opt.optimal_cut is None

    def test_suite_determinism(self) -> None:
        s1 = generate_random_maxcut_suite(
            n_vars=5, edge_prob=0.6, n_instances=3, seed=5, weighted=True
        )
        s2 = generate_random_maxcut_suite(
            n_vars=5, edge_prob=0.6, n_instances=3, seed=5, weighted=True
        )
        assert s1.problem_name == "maxcut"
        assert s1.name == s2.name
        for a, b in zip(s1.instances, s2.instances, strict=True):
            assert np.array_equal(a.edges, b.edges)
            assert a.weights is not None and b.weights is not None
            assert np.allclose(a.weights, b.weights)
            assert a.optimal_cut == b.optimal_cut


class TestMaxCutProblemEvaluation:
    """Tests for MaxCutProblem.evaluate_batch and pipeline execution."""

    def test_evaluate_batch_with_and_without_optimal_and_jit(self) -> None:
        # Weighted triangle
        edges = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
        weights = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        opt = exact_max_cut_value(3, edges, weights)  # 5.0
        assert opt == pytest.approx(5.0)

        inst = MaxCutInstance(
            instance_id="mc_eval",
            n_vars=3,
            edges=edges,
            weights=weights,
            optimal_cut=opt,
        )
        problem = MaxCutProblem()
        assigns = np.array(
            [
                [False, False, True],  # cuts (0,2)=2 and (1,2)=3 -> 5.0 (optimal)
                [False, True, False],  # cuts (0,1)=1 and (1,2)=3 -> 4.0
                [True, True, True],  # cuts nothing -> 0.0
            ],
            dtype=bool,
        )
        res = problem.evaluate_batch(inst, assigns)
        assert np.array_equal(res.is_solved, np.array([True, False, False]))
        assert np.allclose(res.score, np.array([1.0, 4.0 / 5.0, 0.0]))
        assert np.allclose(res.extra["cut_value"], np.array([5.0, 4.0, 0.0]))
        assert np.allclose(
            res.extra["cut_fraction"], np.array([5.0 / 6.0, 4.0 / 6.0, 0.0])
        )

        res_jit = jax.jit(lambda a: problem.evaluate_batch(inst, a))(assigns)
        assert np.array_equal(res_jit.is_solved, res.is_solved)
        assert np.allclose(res_jit.score, res.score)

        # Without optimal_cut: is_solved is all False, score == cut_fraction
        inst_no_opt = MaxCutInstance(
            instance_id="mc_no_opt",
            n_vars=3,
            edges=edges,
            weights=weights,
            optimal_cut=None,
        )
        res_no_opt = problem.evaluate_batch(inst_no_opt, assigns)
        assert not np.any(res_no_opt.is_solved)
        assert np.allclose(res_no_opt.score, np.array([5.0 / 6.0, 4.0 / 6.0, 0.0]))

        # Empty batch & zero edges
        empty_res = problem.evaluate_batch(inst, np.empty((0, 3), dtype=bool))
        assert empty_res.is_solved.shape == (0,)
        assert empty_res.score.shape == (0,)
        assert empty_res.extra["cut_value"].shape == (0,)

        zero_inst = MaxCutInstance(
            "mc_empty", 3, np.empty((0, 2), dtype=np.int32), optimal_cut=0.0
        )
        zero_res = problem.evaluate_batch(zero_inst, assigns[:2])
        assert np.array_equal(zero_res.is_solved, np.array([True, True]))
        assert np.allclose(zero_res.score, np.array([1.0, 1.0]))

        # Large weights preserve float32 optimal_cut solving & clipped cut_fraction <= 1.0
        big_weights = np.array([1e6, 1e6, 1e6], dtype=np.float32)
        big_opt = exact_max_cut_value(3, edges, big_weights)
        big_inst = MaxCutInstance(
            "mc_big", 3, edges, weights=big_weights, optimal_cut=big_opt
        )
        big_res = problem.evaluate_batch(
            big_inst, np.array([[False, False, True]], dtype=bool)
        )
        assert bool(big_res.is_solved[0]) is True
        assert float(big_res.score[0]) <= 1.0
        assert float(big_res.extra["cut_fraction"][0]) <= 1.0

    def test_end_to_end_evaluate_submission(self) -> None:
        suite = generate_random_maxcut_suite(
            n_vars=4, edge_prob=0.6, n_instances=2, seed=0
        )
        report = mcb.evaluate_submission(
            submission=ToyMassActionDualRailCompiler(),
            problem=MaxCutProblem(),
            suite=suite,
            decoder=mcb.FinalMajorityDecoder(),
            sim_config=SimConfig(T=2.0, max_steps=100, n_replicates=4, sim_seed=0),
        )
        assert report.problem_name == "maxcut"
        assert report.summary["n_instances"] == 2
