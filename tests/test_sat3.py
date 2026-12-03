"""Tests for random 3-SAT problem generation, DIMACS I/O, evaluation, and readout validation."""

from __future__ import annotations

import jax
import numpy as np
import pytest
import stochastix as stx

from mcb.problems.sat3 import (
    _PLANTED_PATTERN_PROBS,
    _SAT_SIGN_PATTERNS,
    SAT3Instance,
    SAT3Problem,
    SAT3Readout,
    generate_random_3sat_instance,
    generate_random_3sat_suite,
)


class TestSAT3Generator:
    """Tests for uniform random 3-SAT instance and suite generation."""

    def test_instance_determinism_from_rng(self) -> None:
        inst_a = generate_random_3sat_instance(
            n_vars=6,
            alpha=4.26,
            rng=np.random.default_rng(123),
            instance_id="inst_a",
        )
        inst_b = generate_random_3sat_instance(
            n_vars=6,
            alpha=4.26,
            rng=np.random.default_rng(123),
            instance_id="inst_a",
        )
        inst_c = generate_random_3sat_instance(
            n_vars=6,
            alpha=4.26,
            rng=np.random.default_rng(456),
            instance_id="inst_c",
        )
        assert np.array_equal(inst_a.clauses, inst_b.clauses)
        assert not np.array_equal(inst_a.clauses, inst_c.clauses)

    def test_suite_determinism_from_seed(self) -> None:
        suite_a = generate_random_3sat_suite(n_vars=5, alpha=3.5, n_instances=4, seed=7)
        suite_b = generate_random_3sat_suite(n_vars=5, alpha=3.5, n_instances=4, seed=7)
        suite_c = generate_random_3sat_suite(n_vars=5, alpha=3.5, n_instances=4, seed=8)

        assert suite_a.name == suite_b.name
        assert suite_a.problem_name == "3sat"
        assert len(suite_a.instances) == 4
        for ia, ib in zip(suite_a.instances, suite_b.instances, strict=True):
            assert ia.instance_id == ib.instance_id
            assert np.array_equal(ia.clauses, ib.clauses)
        assert any(
            not np.array_equal(ia.clauses, ic.clauses)
            for ia, ic in zip(suite_a.instances, suite_c.instances, strict=True)
        )

    @pytest.mark.parametrize(
        ("n_vars", "alpha", "expected_clauses"),
        [
            (4, 0.01, 1),  # tiny alpha clamps to 1
            (5, 0.05, 1),  # round(0.25) == 0 -> clamps to 1
            (10, 4.26, 43),
            (5, 2.0, 10),
        ],
    )
    def test_clause_count_formula_and_clamping(
        self, n_vars: int, alpha: float, expected_clauses: int
    ) -> None:
        inst = generate_random_3sat_instance(
            n_vars=n_vars,
            alpha=alpha,
            rng=np.random.default_rng(0),
            instance_id="clamp_test",
        )
        assert inst.n_clauses == expected_clauses
        assert inst.clauses.shape == (expected_clauses, 3)

    def test_generated_clauses_have_three_distinct_valid_vars(self) -> None:
        inst = generate_random_3sat_instance(
            n_vars=8,
            alpha=5.0,
            rng=np.random.default_rng(99),
            instance_id="distinct_vars",
        )
        abs_lits = np.abs(inst.clauses)
        assert np.all(abs_lits >= 1)
        assert np.all(abs_lits <= inst.n_vars)
        for row in abs_lits:
            assert len(set(row.tolist())) == 3

    @pytest.mark.parametrize("bad_alpha", [0.0, -1.0, float("nan"), float("inf")])
    def test_invalid_alpha_rejected(self, bad_alpha: float) -> None:
        with pytest.raises(ValueError, match="alpha"):
            generate_random_3sat_instance(
                n_vars=4,
                alpha=bad_alpha,
                rng=np.random.default_rng(0),
                instance_id="bad",
            )

    def test_planted_instance_is_satisfiable_and_deterministic(self) -> None:
        inst_a = generate_random_3sat_instance(
            n_vars=6,
            alpha=8.0,
            rng=np.random.default_rng(7),
            instance_id="planted_a",
            planted=True,
        )
        inst_b = generate_random_3sat_instance(
            n_vars=6,
            alpha=8.0,
            rng=np.random.default_rng(7),
            instance_id="planted_a",
            planted=True,
        )
        assert np.array_equal(inst_a.clauses, inst_b.clauses)
        assert inst_a.n_clauses == 48

        problem = SAT3Problem()
        all_assigns = np.array(
            [[(mask >> bit) & 1 for bit in range(6)] for mask in range(1 << 6)],
            dtype=bool,
        )
        ev = problem.evaluate_batch(inst_a, all_assigns)
        assert bool(np.any(np.asarray(ev.is_solved)))

    def test_suite_planted_default_and_opt_in(self) -> None:
        unplanted = generate_random_3sat_suite(
            n_vars=5, alpha=3.5, n_instances=3, seed=4
        )
        assert unplanted.name == "random_3sat_n5_a3.5"
        assert unplanted.metadata["planted"] is False

        planted = generate_random_3sat_suite(
            n_vars=6, alpha=8.0, n_instances=4, seed=4, planted=True
        )
        assert planted.name == "random_3sat_n6_a8_planted"
        assert planted.metadata["planted"] is True

        problem = SAT3Problem()
        all_assigns = np.array(
            [[(mask >> bit) & 1 for bit in range(6)] for mask in range(1 << 6)],
            dtype=bool,
        )
        for inst in planted.instances:
            ev = problem.evaluate_batch(inst, all_assigns)
            assert bool(np.any(np.asarray(ev.is_solved)))

    def test_planted_distribution_is_zero_bias(self) -> None:
        assert np.isclose(_PLANTED_PATTERN_PROBS.sum(), 1.0)
        expected_literal_bias = float(
            np.dot(_PLANTED_PATTERN_PROBS, np.sum(_SAT_SIGN_PATTERNS, axis=1))
        )
        assert np.isclose(expected_literal_bias, 0.0)
        assert _PLANTED_PATTERN_PROBS[-1] > 0.0

    def test_invalid_planted_type_rejected(self) -> None:
        with pytest.raises(TypeError, match="planted"):
            generate_random_3sat_instance(
                n_vars=4,
                alpha=2.0,
                rng=np.random.default_rng(0),
                instance_id="bad_planted",
                planted="yes",  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="planted"):
            generate_random_3sat_suite(
                n_vars=4,
                alpha=2.0,
                n_instances=1,
                planted=1,  # type: ignore[arg-type]
            )


class TestSAT3InstanceAndDimacs:
    """Tests for SAT3Instance invariants, read-only clauses, and DIMACS roundtrip."""

    def test_clauses_array_is_readonly_and_int32(
        self, small_sat3_instance: SAT3Instance
    ) -> None:
        assert small_sat3_instance.clauses.dtype == np.int32
        assert small_sat3_instance.clauses.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            small_sat3_instance.clauses[0, 0] = 2

    def test_instance_validation_errors(self) -> None:
        valid_clauses = np.array([[1, 2, 3]], dtype=np.int32)
        with pytest.raises(ValueError, match="n_vars"):
            SAT3Instance(instance_id="bad_n", n_vars=2, clauses=valid_clauses)
        with pytest.raises(ValueError, match="shape"):
            SAT3Instance(
                instance_id="bad_shape",
                n_vars=3,
                clauses=np.array([[1, 2]], dtype=np.int32),
            )
        with pytest.raises(ValueError, match="1 <= \\|lit\\|"):
            SAT3Instance(
                instance_id="bad_lit",
                n_vars=3,
                clauses=np.array([[1, 2, 4]], dtype=np.int32),
            )
        with pytest.raises(ValueError, match="3 distinct"):
            SAT3Instance(
                instance_id="dup_var",
                n_vars=3,
                clauses=np.array([[1, -1, 2]], dtype=np.int32),
            )
        with pytest.raises(ValueError, match="integer dtype"):
            SAT3Instance(
                instance_id="bad_dtype",
                n_vars=3,
                clauses=np.array([[1.0, 2.0, 3.0]]),
            )
        with pytest.raises(ValueError, match="1 <= \\|lit\\|"):
            SAT3Instance(
                instance_id="int64_overflow",
                n_vars=3,
                clauses=np.array([[2**32 + 1, 2, 3]], dtype=np.int64),
            )

    def test_dimacs_roundtrip_standard(self) -> None:
        inst = generate_random_3sat_instance(
            n_vars=5,
            alpha=3.0,
            rng=np.random.default_rng(11),
            instance_id="dimacs_std",
        )
        text = inst.to_dimacs()
        parsed = SAT3Instance.from_dimacs(text, instance_id="dimacs_std")
        assert parsed.n_vars == inst.n_vars
        assert parsed.n_clauses == inst.n_clauses
        assert np.array_equal(parsed.clauses, inst.clauses)

    def test_dimacs_with_comments_multiline_and_multiple_clauses_per_line(
        self,
    ) -> None:
        dimacs_text = """
c Leading comment line
% Percent comment line

p cnf 4 3
c Comment inside body
1 -2
3 0  -1 2 4 0
% Another comment
-3 -4 1
0
"""
        parsed = SAT3Instance.from_dimacs(dimacs_text, instance_id="multiline")
        expected = np.array(
            [[1, -2, 3], [-1, 2, 4], [-3, -4, 1]],
            dtype=np.int32,
        )
        assert parsed.n_vars == 4
        assert parsed.n_clauses == 3
        assert np.array_equal(parsed.clauses, expected)

    def test_dimacs_satlib_trailing_percent_eof_marker(self) -> None:
        satlib_text = "c SATLIB format\np cnf 3 1\n1 -2 3 0\n%\n0\n"
        parsed = SAT3Instance.from_dimacs(satlib_text, instance_id="satlib")
        assert parsed.n_vars == 3
        assert parsed.n_clauses == 1
        assert np.array_equal(parsed.clauses, np.array([[1, -2, 3]], dtype=np.int32))

    def test_dimacs_parse_errors(self) -> None:
        with pytest.raises(ValueError, match="Missing 'p cnf'"):
            SAT3Instance.from_dimacs("c only comments\n", instance_id="no_hdr")
        with pytest.raises(ValueError, match="Duplicate"):
            SAT3Instance.from_dimacs(
                "p cnf 3 1\np cnf 3 1\n1 2 3 0\n", instance_id="dup_hdr"
            )
        with pytest.raises(ValueError, match="Unterminated"):
            SAT3Instance.from_dimacs("p cnf 3 1\n1 2 3\n", instance_id="unterm")
        with pytest.raises(ValueError, match="declared 2 clauses"):
            SAT3Instance.from_dimacs("p cnf 3 2\n1 2 3 0\n", instance_id="mismatch")


class TestSAT3ProblemEvaluateAndReadout:
    """Tests for vectorized SAT3Problem.evaluate_batch and validate_readout."""

    def test_evaluate_batch_sat_partial_unsat(self, sat3_problem: SAT3Problem) -> None:
        # Clauses: (x1 v x2 v x3), (~x1 v ~x2 v ~x3), (x1 v ~x2 v x3)
        clauses = np.array([[1, 2, 3], [-1, -2, -3], [1, -2, 3]], dtype=np.int32)
        inst = SAT3Instance(instance_id="eval_test", n_vars=3, clauses=clauses)

        assignments = np.array(
            [
                [True, False, False],  # c1: T, c2: T, c3: T -> 3/3 SAT
                [True, True, True],  # c1: T, c2: F, c3: T -> 2/3
                [False, True, False],  # c1: T, c2: T, c3: F -> 2/3
            ],
            dtype=bool,
        )
        res = sat3_problem.evaluate_batch(inst, assignments)
        assert isinstance(res.is_solved, jax.Array)
        assert isinstance(res.score, jax.Array)
        assert np.array_equal(res.is_solved, np.array([True, False, False]))
        assert np.allclose(res.score, np.array([1.0, 2.0 / 3.0, 2.0 / 3.0]))
        assert np.array_equal(res.extra["clauses_satisfied"], np.array([3, 2, 2]))

        # JIT compatibility
        res_jit = jax.jit(lambda a: sat3_problem.evaluate_batch(inst, a))(assignments)
        assert np.array_equal(res_jit.is_solved, res.is_solved)
        assert np.allclose(res_jit.score, res.score)

    def test_evaluate_batch_all_unsat_clause_set(
        self, sat3_problem: SAT3Problem
    ) -> None:
        # Construct an UNSAT formula on 3 vars by enumerating all 8 clauses
        clauses = np.array(
            [
                [1, 2, 3],
                [1, 2, -3],
                [1, -2, 3],
                [1, -2, -3],
                [-1, 2, 3],
                [-1, 2, -3],
                [-1, -2, 3],
                [-1, -2, -3],
            ],
            dtype=np.int32,
        )
        inst = SAT3Instance(instance_id="unsat_3", n_vars=3, clauses=clauses)
        all_assigns = np.array(
            [[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(8)], dtype=bool
        )
        res = sat3_problem.evaluate_batch(inst, all_assigns)
        assert not np.any(res.is_solved)
        assert np.allclose(res.score, np.full(8, 7.0 / 8.0))

    def test_evaluate_batch_empty_assignments_and_zero_clauses(
        self, sat3_problem: SAT3Problem, small_sat3_instance: SAT3Instance
    ) -> None:
        empty_assigns = np.empty((0, 3), dtype=bool)
        res_empty = sat3_problem.evaluate_batch(small_sat3_instance, empty_assigns)
        assert res_empty.is_solved.shape == (0,)
        assert res_empty.score.shape == (0,)
        assert res_empty.extra["clauses_satisfied"].shape == (0,)

        zero_clause_inst = SAT3Instance(
            instance_id="zero_clauses",
            n_vars=3,
            clauses=np.empty((0, 3), dtype=np.int32),
        )
        assigns = np.array([[False, False, False], [True, True, True]], dtype=bool)
        res_zero = sat3_problem.evaluate_batch(zero_clause_inst, assigns)
        assert np.array_equal(res_zero.is_solved, np.array([True, True]))
        assert np.allclose(res_zero.score, np.array([1.0, 1.0]))

    def test_evaluate_batch_wrong_shapes_raise(
        self, sat3_problem: SAT3Problem, small_sat3_instance: SAT3Instance
    ) -> None:
        with pytest.raises(ValueError, match="2D"):
            sat3_problem.evaluate_batch(
                small_sat3_instance, np.array([True, False, True])
            )
        with pytest.raises(ValueError, match="variables"):
            sat3_problem.evaluate_batch(
                small_sat3_instance, np.array([[True, False]], dtype=bool)
            )

    def test_validate_readout_failures(
        self, sat3_problem: SAT3Problem, small_sat3_instance: SAT3Instance
    ) -> None:
        reactions = [
            stx.Reaction(f"x{i}_T -> x{i}_F", stx.kinetics.MassAction(1.0))
            for i in range(1, 4)
        ]
        net = stx.ReactionNetwork(reactions)

        with pytest.raises(ValueError, match="Expected SAT3Readout"):
            sat3_problem.validate_readout("not_a_readout", net, small_sat3_instance)

        # Wrong variable count
        with pytest.raises(ValueError, match="variable pairs"):
            sat3_problem.validate_readout(
                SAT3Readout(var_species=(("x1_T", "x1_F"), ("x2_T", "x2_F"))),
                net,
                small_sat3_instance,
            )

        # Missing species in network
        with pytest.raises(ValueError, match="not in network.species"):
            sat3_problem.validate_readout(
                SAT3Readout(
                    var_species=(
                        ("x1_T", "x1_F"),
                        ("x2_T", "x2_F"),
                        ("x3_T", "missing_species"),
                    )
                ),
                net,
                small_sat3_instance,
            )

        # Duplicate species
        with pytest.raises(ValueError, match="Duplicate readout species"):
            sat3_problem.validate_readout(
                SAT3Readout(
                    var_species=(
                        ("x1_T", "x1_F"),
                        ("x2_T", "x2_F"),
                        ("x1_T", "x3_F"),
                    )
                ),
                net,
                small_sat3_instance,
            )
