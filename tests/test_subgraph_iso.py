"""Tests for Subgraph Isomorphism problem generation, validation, evaluation, and I/O."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import jax
import numpy as np
import pytest

import mcb
from mcb.decoding.categorical import (
    FinalArgmaxDecoder,
    FinalCategoricalRatioSoftDecoder,
)
from mcb.decoding.discretizers import CategoricalSampler
from mcb.io.serialization import load_suite, save_suite
from mcb.problems.base import OneHotReadout
from mcb.problems.subgraph_iso import (
    SubgraphIsoInstance,
    SubgraphIsoProblem,
    generate_random_subgraph_iso_instance,
    generate_random_subgraph_iso_suite,
)
from mcb.types import SimConfig
from tests.fixtures_submissions import ToyMassActionSubgraphIsoCompiler


def _all_injective_mappings(n_pattern: int, n_target: int) -> np.ndarray:
    return np.array(
        list(itertools.permutations(range(n_target), n_pattern)), dtype=np.int32
    )


class TestSubgraphIsoGeneratorAndInstance:
    """Tests for SubgraphIsoInstance invariants and planted/unplanted generators."""

    @pytest.mark.parametrize("induced", [False, True])
    def test_planted_instance_is_solvable_and_deterministic(
        self, induced: bool
    ) -> None:
        inst1 = generate_random_subgraph_iso_instance(
            n_pattern=4,
            n_target=6,
            pattern_edge_prob=0.6,
            target_edge_prob=0.2,
            rng=np.random.default_rng(42),
            instance_id="si_1",
            induced=induced,
            planted=True,
        )
        inst2 = generate_random_subgraph_iso_instance(
            n_pattern=4,
            n_target=6,
            pattern_edge_prob=0.6,
            target_edge_prob=0.2,
            rng=np.random.default_rng(42),
            instance_id="si_1",
            induced=induced,
            planted=True,
        )
        assert inst1.induced is induced
        assert np.array_equal(inst1.pattern_edges, inst2.pattern_edges)
        assert np.array_equal(inst1.target_edges, inst2.target_edges)
        assert inst1.pattern_edges.dtype == np.int32
        assert inst1.target_edges.dtype == np.int32
        assert inst1.pattern_edges.flags.writeable is False
        assert inst1.target_edges.flags.writeable is False

        problem = SubgraphIsoProblem()
        ev = problem.evaluate_batch(inst1, _all_injective_mappings(4, 6))
        assert bool(np.any(np.asarray(ev.is_solved)))

    @pytest.mark.parametrize("induced", [False, True])
    @pytest.mark.parametrize("edge_prob", [0.0, 1.0])
    def test_planted_boundary_sizes_and_densities(
        self, induced: bool, edge_prob: float
    ) -> None:
        # Full graph isomorphism (n_pattern == n_target) and empty/complete densities
        inst = generate_random_subgraph_iso_instance(
            n_pattern=4,
            n_target=4,
            pattern_edge_prob=edge_prob,
            target_edge_prob=1.0 - edge_prob,
            rng=np.random.default_rng(7),
            instance_id="si_boundary",
            induced=induced,
            planted=True,
        )
        ev = SubgraphIsoProblem().evaluate_batch(inst, _all_injective_mappings(4, 4))
        assert bool(np.any(np.asarray(ev.is_solved)))

    def test_suite_defaults_naming_roundtrip_and_validation_errors(
        self, tmp_path: Path
    ) -> None:
        s_def = generate_random_subgraph_iso_suite(n_instances=3, seed=7)
        assert s_def.problem_name == "subgraph_iso"
        assert s_def.name == "random_subiso_noninduced_k4_n8_ph0.5_pg0.5_unplanted"
        assert s_def.metadata["induced"] is False
        assert s_def.metadata["planted"] is False
        assert all(inst.induced is False for inst in s_def.instances)

        s_ind_planted = generate_random_subgraph_iso_suite(
            n_pattern=3,
            n_target=5,
            pattern_edge_prob=0.4,
            target_edge_prob=0.6,
            n_instances=2,
            seed=3,
            induced=True,
            planted=True,
        )
        assert s_ind_planted.name == "random_subiso_induced_k3_n5_ph0.4_pg0.6_planted"
        assert s_ind_planted.metadata["induced"] is True
        assert s_ind_planted.metadata["planted"] is True

        # JSON save/load roundtrip preserves edges and induced flag
        suite_path = tmp_path / "subiso_suite.json"
        save_suite(s_ind_planted, suite_path)
        loaded = load_suite(suite_path)
        assert loaded.problem_name == "subgraph_iso"
        assert loaded.name == s_ind_planted.name
        assert len(loaded.instances) == len(s_ind_planted.instances)
        for orig, rest in zip(s_ind_planted.instances, loaded.instances, strict=True):
            assert isinstance(rest, SubgraphIsoInstance)
            assert rest.instance_id == orig.instance_id
            assert rest.n_pattern == orig.n_pattern
            assert rest.n_target == orig.n_target
            assert rest.induced is orig.induced
            assert np.array_equal(rest.pattern_edges, orig.pattern_edges)
            assert np.array_equal(rest.target_edges, orig.target_edges)

        # Serialization error guards: missing or non-bool induced
        bad_missing = tmp_path / "missing_induced.json"
        payload = json.loads(suite_path.read_text(encoding="utf-8"))
        del payload["instances"][0]["induced"]
        bad_missing.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="induced"):
            load_suite(bad_missing)

        bad_type = tmp_path / "bad_induced_type.json"
        payload["instances"][0]["induced"] = 1
        bad_type.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(TypeError, match="induced"):
            load_suite(bad_type)

        # Validation errors
        with pytest.raises(ValueError, match="n_target"):
            SubgraphIsoInstance(
                "small_target",
                n_pattern=4,
                n_target=3,
                pattern_edges=np.empty((0, 2), dtype=np.int32),
                target_edges=np.empty((0, 2), dtype=np.int32),
            )
        with pytest.raises(ValueError, match="n_pattern"):
            SubgraphIsoInstance(
                "small_pat",
                n_pattern=1,
                n_target=3,
                pattern_edges=np.empty((0, 2), dtype=np.int32),
                target_edges=np.empty((0, 2), dtype=np.int32),
            )
        with pytest.raises(TypeError, match="induced"):
            SubgraphIsoInstance(
                "bad_ind",
                n_pattern=2,
                n_target=3,
                pattern_edges=np.empty((0, 2), dtype=np.int32),
                target_edges=np.empty((0, 2), dtype=np.int32),
                induced="yes",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="self-loops"):
            SubgraphIsoInstance(
                "loop",
                n_pattern=2,
                n_target=3,
                pattern_edges=np.array([[0, 0]], dtype=np.int32),
                target_edges=np.empty((0, 2), dtype=np.int32),
            )
        with pytest.raises(ValueError, match="pattern_edge_prob"):
            generate_random_subgraph_iso_suite(pattern_edge_prob=1.5)
        with pytest.raises(ValueError, match="target_edge_prob"):
            generate_random_subgraph_iso_suite(target_edge_prob=-0.1)
        with pytest.raises(TypeError, match="planted"):
            generate_random_subgraph_iso_suite(planted="yes")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="induced"):
            generate_random_subgraph_iso_suite(induced=1)  # type: ignore[arg-type]


class TestSubgraphIsoProblemEvaluation:
    """Tests for SubgraphIsoProblem evaluation (non-induced & induced), readout, and pipeline."""

    def test_evaluate_batch_non_induced_and_induced_semantics_and_jit(self) -> None:
        # Pattern H: path 0-1-2 (edges (0,1), (1,2); non-edge (0,2))
        # Target G: triangle 0-1-2 plus pendant edge 2-3
        p_edges = np.array([[0, 1], [1, 2]], dtype=np.int32)
        t_edges = np.array([[0, 1], [1, 2], [0, 2], [2, 3]], dtype=np.int32)
        inst_nonind = SubgraphIsoInstance(
            "p3_in_paw_nonind", 3, 4, p_edges, t_edges, induced=False
        )
        inst_ind = SubgraphIsoInstance(
            "p3_in_paw_ind", 3, 4, p_edges, t_edges, induced=True
        )
        problem = SubgraphIsoProblem()

        assigns = np.array(
            [
                [
                    0,
                    1,
                    2,
                ],  # injective, edges match, but (0,2) is edge in G -> non-induced OK, induced FAIL
                [0, 2, 3],  # injective, (0,2),(2,3) in G and (0,3) not in G -> both OK
                [
                    0,
                    1,
                    0,
                ],  # collision (0,2), edges (0,1)&(1,0) in G -> fails injectivity
                [0, 0, 0],  # 3 collisions, 0 edges -> score 0.0 in both modes
            ],
            dtype=np.int32,
        )

        # Non-induced: n_pairs=3, n_pattern_edges=2 -> denominator 5
        res_nonind = problem.evaluate_batch(inst_nonind, assigns)
        assert np.array_equal(
            res_nonind.is_solved, np.array([True, True, False, False])
        )
        assert np.allclose(res_nonind.score, np.array([1.0, 1.0, 4.0 / 5.0, 0.0]))
        assert np.array_equal(res_nonind.extra["collisions"], np.array([0, 0, 1, 3]))
        assert np.array_equal(
            res_nonind.extra["edge_violations"], np.array([0, 0, 0, 2])
        )

        # Induced: n_pairs=3, n_edge_constraints=3 -> denominator 6
        res_ind = problem.evaluate_batch(inst_ind, assigns)
        assert np.array_equal(res_ind.is_solved, np.array([False, True, False, False]))
        assert np.allclose(res_ind.score, np.array([5.0 / 6.0, 1.0, 4.0 / 6.0, 0.0]))
        assert np.array_equal(res_ind.extra["collisions"], np.array([0, 0, 1, 3]))
        assert np.array_equal(res_ind.extra["edge_violations"], np.array([1, 0, 1, 3]))

        # JIT compatibility for both modes
        for inst, expected in ((inst_nonind, res_nonind), (inst_ind, res_ind)):
            res_jit = jax.jit(lambda a, _inst=inst: problem.evaluate_batch(_inst, a))(
                assigns
            )
            assert np.array_equal(res_jit.is_solved, expected.is_solved)
            assert np.allclose(res_jit.score, expected.score)

        # Reject invalid dtypes, shapes, and out-of-range target indices
        with pytest.raises(ValueError, match="integer dtype"):
            problem.evaluate_batch(
                inst_nonind, np.array([[True, False, True]], dtype=bool)
            )
        with pytest.raises(ValueError, match="integer dtype"):
            problem.evaluate_batch(
                inst_nonind, np.array([[0.0, 1.0, 2.0]], dtype=np.float32)
            )
        with pytest.raises(ValueError, match="0 <= v < 4"):
            problem.evaluate_batch(inst_nonind, np.array([[0, 1, 4]], dtype=np.int32))
        with pytest.raises(ValueError, match="0 <= v < 4"):
            problem.evaluate_batch(inst_nonind, np.array([[-1, 1, 2]], dtype=np.int32))
        with pytest.raises(ValueError, match="pattern vertices"):
            problem.evaluate_batch(inst_nonind, np.array([[0, 1]], dtype=np.int32))

        # Empty batch & zero pattern edges
        empty_res = problem.evaluate_batch(
            inst_nonind, np.empty((0, 3), dtype=np.int32)
        )
        assert empty_res.is_solved.shape == (0,)
        assert empty_res.score.shape == (0,)
        assert empty_res.extra["collisions"].shape == (0,)
        assert empty_res.extra["edge_violations"].shape == (0,)

        zero_p_inst = SubgraphIsoInstance(
            "empty_pattern",
            3,
            4,
            np.empty((0, 2), dtype=np.int32),
            t_edges,
            induced=False,
        )
        zero_res = problem.evaluate_batch(
            zero_p_inst, np.array([[0, 1, 2], [0, 0, 0]], dtype=np.int32)
        )
        assert np.array_equal(zero_res.is_solved, np.array([True, False]))
        assert np.allclose(zero_res.score, np.array([1.0, 0.0]))

        # Induced empty pattern (independent set): non-edges must be preserved in G
        zero_p_ind = SubgraphIsoInstance(
            "empty_pattern_ind",
            2,
            4,
            np.empty((0, 2), dtype=np.int32),
            t_edges,  # (0, 3) is a non-edge; (0, 1) is an edge
            induced=True,
        )
        zero_ind_res = problem.evaluate_batch(
            zero_p_ind, np.array([[0, 3], [0, 1], [0, 0]], dtype=np.int32)
        )
        assert np.array_equal(zero_ind_res.is_solved, np.array([True, False, False]))
        assert np.allclose(zero_ind_res.score, np.array([1.0, 0.5, 0.0]))
        assert np.array_equal(zero_ind_res.extra["collisions"], np.array([0, 0, 1]))
        assert np.array_equal(
            zero_ind_res.extra["edge_violations"], np.array([0, 1, 1])
        )

    def test_validate_readout_errors(self) -> None:
        inst = SubgraphIsoInstance(
            "ro_check",
            2,
            3,
            np.array([[0, 1]], dtype=np.int32),
            np.array([[0, 1], [1, 2]], dtype=np.int32),
        )
        sys_ok = ToyMassActionSubgraphIsoCompiler().build(inst)
        problem = SubgraphIsoProblem()
        problem.validate_readout(sys_ok.readout, sys_ok.network, inst)

        with pytest.raises(ValueError, match="Expected OneHotReadout"):
            problem.validate_readout("bad", sys_ok.network, inst)
        with pytest.raises(ValueError, match="length 3"):
            problem.validate_readout(
                OneHotReadout((("p0_t0", "p0_t1"), ("p1_t0", "p1_t1"))),
                sys_ok.network,
                inst,
            )
        with pytest.raises(ValueError, match="Duplicate readout species"):
            problem.validate_readout(
                OneHotReadout(
                    (("p0_t0", "p0_t1", "p0_t2"), ("p0_t0", "p1_t1", "p1_t2"))
                ),
                sys_ok.network,
                inst,
            )

    def test_end_to_end_evaluate_submission_hard_and_soft(self) -> None:
        suite = generate_random_subgraph_iso_suite(
            n_pattern=3,
            n_target=4,
            n_instances=2,
            seed=0,
            induced=True,
            planted=True,
        )
        reports = mcb.evaluate_submission(
            submission=ToyMassActionSubgraphIsoCompiler(),
            problem=SubgraphIsoProblem(),
            suite=suite,
            decoder={
                "argmax": FinalArgmaxDecoder(),
                "cat_sample": FinalCategoricalRatioSoftDecoder().with_discretizer(
                    CategoricalSampler(n_samples=2)
                ),
            },
            sim_config=SimConfig(T=2.0, max_steps=100, n_replicates=4, sim_seed=0),
        )
        assert reports["argmax"].problem_name == "subgraph_iso"
        assert reports["argmax"].summary["n_instances"] == 2
        assert reports["cat_sample"].instance_reports[0].n_assignments == 8
