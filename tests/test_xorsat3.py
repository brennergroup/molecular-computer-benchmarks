"""Tests for random 3-XORSAT problem generation, validation, and evaluation."""

from __future__ import annotations

import jax
import numpy as np
import pytest

import mcb
from mcb.problems.xorsat3 import (
    XORSAT3Instance,
    XORSAT3Problem,
    generate_random_3xorsat_instance,
    generate_random_3xorsat_suite,
)
from mcb.types import SimConfig
from tests.fixtures_submissions import ToyMassActionDualRailCompiler


class TestXORSAT3GeneratorAndInstance:
    """Tests for 3-XORSAT instance invariants and suite generation."""

    def test_planted_instance_is_satisfiable_and_deterministic(self) -> None:
        rng1 = np.random.default_rng(7)
        inst1 = generate_random_3xorsat_instance(
            n_vars=6, alpha=1.5, rng=rng1, instance_id="xor_1", planted=True
        )
        rng2 = np.random.default_rng(7)
        inst2 = generate_random_3xorsat_instance(
            n_vars=6, alpha=1.5, rng=rng2, instance_id="xor_1", planted=True
        )
        assert np.array_equal(inst1.clauses, inst2.clauses)
        assert np.array_equal(inst1.rhs, inst2.rhs)
        assert inst1.clauses.dtype == np.int32
        assert inst1.rhs.dtype == np.int32
        assert inst1.clauses.flags.writeable is False
        assert inst1.rhs.flags.writeable is False

        # Brute-force verify at least one satisfying assignment exists
        problem = XORSAT3Problem()
        all_assigns = np.array(
            [[(mask >> bit) & 1 for bit in range(6)] for mask in range(1 << 6)],
            dtype=bool,
        )
        ev = problem.evaluate_batch(inst1, all_assigns)
        assert bool(np.any(np.asarray(ev.is_solved)))

    def test_suite_generation_determinism_and_defaults(self) -> None:
        s_def = generate_random_3xorsat_suite(n_vars=5, n_instances=3, seed=12)
        assert s_def.problem_name == "3xorsat"
        assert s_def.name == "random_3xorsat_n5_a0.75_unplanted"
        assert s_def.metadata["alpha"] == 0.75
        assert s_def.metadata["planted"] is False

        inst_def = generate_random_3xorsat_instance(
            n_vars=5,
            alpha=0.75,
            rng=np.random.default_rng(12),
            instance_id="xorsat3_0000",
        )
        assert np.array_equal(s_def.instances[0].clauses, inst_def.clauses)
        assert np.array_equal(s_def.instances[0].rhs, inst_def.rhs)

        s1 = generate_random_3xorsat_suite(
            n_vars=5, alpha=0.9, n_instances=3, seed=12, planted=False
        )
        s2 = generate_random_3xorsat_suite(
            n_vars=5, alpha=0.9, n_instances=3, seed=12, planted=False
        )
        assert s1.problem_name == "3xorsat"
        assert s1.name == s2.name
        assert s1.metadata["planted"] is False
        assert len(s1.instances) == 3
        for a, b in zip(s1.instances, s2.instances, strict=True):
            assert a.instance_id == b.instance_id
            assert np.array_equal(a.clauses, b.clauses)
            assert np.array_equal(a.rhs, b.rhs)

        with pytest.raises(TypeError, match="planted"):
            generate_random_3xorsat_instance(
                n_vars=4,
                alpha=0.75,
                rng=np.random.default_rng(0),
                instance_id="bad_planted",
                planted=0,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="planted"):
            generate_random_3xorsat_suite(
                n_vars=4,
                planted="true",  # type: ignore[arg-type]
            )

    def test_instance_validation_errors(self) -> None:
        valid_c = np.array([[0, 1, 2]], dtype=np.int32)
        valid_r = np.array([1], dtype=np.int32)

        with pytest.raises(ValueError, match="n_vars"):
            XORSAT3Instance("bad", n_vars=2, clauses=valid_c, rhs=valid_r)
        with pytest.raises(ValueError, match="shape"):
            XORSAT3Instance(
                "bad", n_vars=3, clauses=np.array([[0, 1]], dtype=np.int32), rhs=valid_r
            )
        with pytest.raises(ValueError, match="0 <= v"):
            XORSAT3Instance(
                "bad",
                n_vars=3,
                clauses=np.array([[0, 1, 3]], dtype=np.int32),
                rhs=valid_r,
            )
        with pytest.raises(ValueError, match="3 distinct"):
            XORSAT3Instance(
                "bad",
                n_vars=3,
                clauses=np.array([[0, 1, 1]], dtype=np.int32),
                rhs=valid_r,
            )
        with pytest.raises(ValueError, match="rhs must have shape"):
            XORSAT3Instance(
                "bad",
                n_vars=3,
                clauses=valid_c,
                rhs=np.array([0, 1], dtype=np.int32),
            )
        with pytest.raises(ValueError, match=r"\{0, 1\}"):
            XORSAT3Instance(
                "bad",
                n_vars=3,
                clauses=valid_c,
                rhs=np.array([2], dtype=np.int32),
            )
        with pytest.raises(ValueError, match="instance_id"):
            XORSAT3Instance("  ", n_vars=3, clauses=valid_c, rhs=valid_r)
        with pytest.raises(TypeError, match="seed"):
            generate_random_3xorsat_suite(n_vars=4, seed=True)  # type: ignore[arg-type]

        # Bool rhs normalizes cleanly
        bool_rhs_inst = XORSAT3Instance(
            "ok", n_vars=3, clauses=valid_c, rhs=np.array([True], dtype=bool)
        )
        assert bool_rhs_inst.rhs.dtype == np.int32
        assert np.array_equal(bool_rhs_inst.rhs, np.array([1], dtype=np.int32))


class TestXORSAT3ProblemEvaluation:
    """Tests for XORSAT3Problem evaluation, readout validation, and pipeline run."""

    def test_evaluate_batch_exact_partial_empty_and_jit(self) -> None:
        # Eq 0: x0 ^ x1 ^ x2 = 1
        # Eq 1: x0 ^ x1 ^ x3 = 0
        inst = XORSAT3Instance(
            instance_id="xor_eval",
            n_vars=4,
            clauses=np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int32),
            rhs=np.array([1, 0], dtype=np.int32),
        )
        problem = XORSAT3Problem()
        assigns = np.array(
            [
                [True, False, False, True],  # 1^0^0=1 (ok), 1^0^1=0 (ok) -> 2/2
                [True, True, True, False],  # 1^1^1=1 (ok), 1^1^0=0 (ok) -> 2/2
                [False, False, False, True],  # 0 (no), 1 (no) -> 0/2
                [True, False, True, True],  # 0 (no), 0 (ok) -> 1/2
            ],
            dtype=bool,
        )
        res = problem.evaluate_batch(inst, assigns)
        assert np.array_equal(res.is_solved, np.array([True, True, False, False]))
        assert np.allclose(res.score, np.array([1.0, 1.0, 0.0, 0.5]))
        assert np.array_equal(res.extra["clauses_satisfied"], np.array([2, 2, 0, 1]))

        res_jit = jax.jit(lambda a: problem.evaluate_batch(inst, a))(assigns)
        assert np.array_equal(res_jit.is_solved, res.is_solved)
        assert np.allclose(res_jit.score, res.score)

        # Empty batch
        empty_res = problem.evaluate_batch(inst, np.empty((0, 4), dtype=bool))
        assert empty_res.is_solved.shape == (0,)
        assert empty_res.score.shape == (0,)
        assert empty_res.extra["clauses_satisfied"].shape == (0,)

        # Zero clauses
        zero_inst = XORSAT3Instance(
            instance_id="xor_zero",
            n_vars=3,
            clauses=np.empty((0, 3), dtype=np.int32),
            rhs=np.empty((0,), dtype=np.int32),
        )
        zero_res = problem.evaluate_batch(
            zero_inst, np.array([[False, True, False]], dtype=bool)
        )
        assert np.array_equal(zero_res.is_solved, np.array([True]))
        assert np.allclose(zero_res.score, np.array([1.0]))

    def test_end_to_end_evaluate_submission(self) -> None:
        suite = generate_random_3xorsat_suite(
            n_vars=4, alpha=1.0, n_instances=2, seed=0
        )
        report = mcb.evaluate_submission(
            submission=ToyMassActionDualRailCompiler(),
            problem=XORSAT3Problem(),
            suite=suite,
            decoder=mcb.FinalMajorityDecoder(),
            sim_config=SimConfig(T=2.0, max_steps=100, n_replicates=4, sim_seed=0),
        )
        assert report.problem_name == "3xorsat"
        assert report.summary["n_instances"] == 2
