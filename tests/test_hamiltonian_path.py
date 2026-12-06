"""Tests for Hamiltonian Path / Cycle problem generation, validation, evaluation, and I/O."""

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
from mcb.problems.hamiltonian_path import (
    HamiltonianPathInstance,
    HamiltonianPathProblem,
    generate_random_hamiltonian_path_instance,
    generate_random_hamiltonian_path_suite,
)
from mcb.types import SimConfig
from tests.fixtures_submissions import ToyMassActionHamiltonianPathCompiler


def _all_permutations(n: int) -> np.ndarray:
    return np.array(list(itertools.permutations(range(n))), dtype=np.int32)


class TestHamiltonianPathGeneratorAndInstance:
    """Tests for HamiltonianPathInstance invariants and all generator toggles."""

    @pytest.mark.parametrize("directed", [True, False])
    @pytest.mark.parametrize(
        ("cycle", "pin_endpoints"),
        [(False, True), (False, False), (True, False)],
    )
    def test_planted_all_toggle_combinations_are_solvable_and_deterministic(
        self,
        directed: bool,
        cycle: bool,
        pin_endpoints: bool,
    ) -> None:
        inst1 = generate_random_hamiltonian_path_instance(
            n_vars=5,
            edge_prob=0.1,
            rng=np.random.default_rng(42),
            instance_id="hp_1",
            directed=directed,
            cycle=cycle,
            pin_endpoints=pin_endpoints,
            planted=True,
        )
        inst2 = generate_random_hamiltonian_path_instance(
            n_vars=5,
            edge_prob=0.1,
            rng=np.random.default_rng(42),
            instance_id="hp_1",
            directed=directed,
            cycle=cycle,
            pin_endpoints=pin_endpoints,
            planted=True,
        )
        assert inst1.directed is directed
        assert inst1.cycle is cycle
        assert (inst1.start is not None and inst1.end is not None) is pin_endpoints
        assert np.array_equal(inst1.edges, inst2.edges)
        assert inst1.start == inst2.start
        assert inst1.end == inst2.end
        assert inst1.edges.dtype == np.int32
        assert inst1.edges.flags.writeable is False

        ev = HamiltonianPathProblem().evaluate_batch(inst1, _all_permutations(5))
        assert bool(np.any(np.asarray(ev.is_solved)))

    @pytest.mark.parametrize("directed", [True, False])
    @pytest.mark.parametrize("edge_prob", [0.0, 1.0])
    def test_boundary_edge_probs_planted_and_unplanted(
        self, directed: bool, edge_prob: float
    ) -> None:
        inst_unp = generate_random_hamiltonian_path_instance(
            n_vars=4,
            edge_prob=edge_prob,
            rng=np.random.default_rng(1),
            instance_id="hp_unp",
            directed=directed,
            planted=False,
        )
        expected_edges = 0 if edge_prob == 0.0 else (12 if directed else 6)
        assert inst_unp.n_edges == expected_edges

        inst_plt = generate_random_hamiltonian_path_instance(
            n_vars=4,
            edge_prob=edge_prob,
            rng=np.random.default_rng(1),
            instance_id="hp_plt",
            directed=directed,
            planted=True,
        )
        ev = HamiltonianPathProblem().evaluate_batch(inst_plt, _all_permutations(4))
        assert bool(np.any(np.asarray(ev.is_solved)))

    def test_adleman_defaults_roundtrip_and_validation_errors(
        self, tmp_path: Path
    ) -> None:
        # Default suite follows Adleman's setting: directed, path, pinned endpoints, n=7
        s_def = generate_random_hamiltonian_path_suite(n_instances=3, seed=5)
        assert s_def.problem_name == "hamiltonian_path"
        assert s_def.name == "random_ham_directed_stpath_n7_p0.35_unplanted"
        assert s_def.metadata["n_vars"] == 7
        assert s_def.metadata["directed"] is True
        assert s_def.metadata["cycle"] is False
        assert s_def.metadata["pin_endpoints"] is True
        assert s_def.metadata["planted"] is False
        for inst in s_def.instances:
            assert inst.directed is True
            assert inst.cycle is False
            assert inst.start is not None
            assert inst.end is not None
            assert inst.start != inst.end

        # Cycle mode defaults pin_endpoints to False automatically
        s_cyc = generate_random_hamiltonian_path_suite(
            n_vars=4,
            edge_prob=0.5,
            n_instances=2,
            seed=2,
            directed=False,
            cycle=True,
            planted=True,
        )
        assert s_cyc.name == "random_ham_undirected_cycle_n4_p0.5_planted"
        assert s_cyc.metadata["pin_endpoints"] is False
        assert all(i.start is None and i.end is None for i in s_cyc.instances)

        # JSON save/load roundtrip preserves all fields (both pinned and unpinned)
        for suite, fname in ((s_def, "hp_def.json"), (s_cyc, "hp_cyc.json")):
            path = tmp_path / fname
            save_suite(suite, path)
            loaded = load_suite(path)
            assert loaded.problem_name == "hamiltonian_path"
            assert loaded.name == suite.name
            for orig, rest in zip(suite.instances, loaded.instances, strict=True):
                assert isinstance(rest, HamiltonianPathInstance)
                assert rest.instance_id == orig.instance_id
                assert rest.n_vars == orig.n_vars
                assert rest.directed is orig.directed
                assert rest.cycle is orig.cycle
                assert rest.start == orig.start
                assert rest.end == orig.end
                assert np.array_equal(rest.edges, orig.edges)

        # Serialization guards on missing / bad types
        bad_path = tmp_path / "bad_hp.json"
        payload = json.loads((tmp_path / "hp_def.json").read_text(encoding="utf-8"))
        payload["instances"][0]["start"] = True
        bad_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(TypeError, match="start"):
            load_suite(bad_path)

        # Directed allows both (0, 1) and (1, 0), but rejects duplicate (0, 1)
        inst_bi = HamiltonianPathInstance(
            "bi",
            n_vars=2,
            edges=np.array([[0, 1], [1, 0]], dtype=np.int32),
            directed=True,
            cycle=True,
        )
        assert inst_bi.n_edges == 2

        with pytest.raises(ValueError, match="duplicate"):
            HamiltonianPathInstance(
                "dup_dir",
                n_vars=3,
                edges=np.array([[0, 1], [0, 1]], dtype=np.int32),
                directed=True,
            )
        with pytest.raises(ValueError, match="duplicate"):
            HamiltonianPathInstance(
                "dup_undir",
                n_vars=3,
                edges=np.array([[0, 1], [1, 0]], dtype=np.int32),
                directed=False,
            )
        with pytest.raises(ValueError, match="n_vars"):
            HamiltonianPathInstance(
                "small_undir_cycle",
                n_vars=2,
                edges=np.array([[0, 1]], dtype=np.int32),
                directed=False,
                cycle=True,
            )
        with pytest.raises(ValueError, match="cycle=True"):
            HamiltonianPathInstance(
                "cycle_with_start",
                n_vars=3,
                edges=np.empty((0, 2), dtype=np.int32),
                cycle=True,
                start=0,
            )
        with pytest.raises(ValueError, match="distinct"):
            HamiltonianPathInstance(
                "same_endpoints",
                n_vars=3,
                edges=np.empty((0, 2), dtype=np.int32),
                start=1,
                end=1,
            )
        with pytest.raises(ValueError, match="0 <= start < 3"):
            HamiltonianPathInstance(
                "bad_start",
                n_vars=3,
                edges=np.empty((0, 2), dtype=np.int32),
                start=3,
            )
        with pytest.raises(ValueError, match="pin_endpoints=True"):
            generate_random_hamiltonian_path_suite(cycle=True, pin_endpoints=True)
        with pytest.raises(TypeError, match="directed"):
            generate_random_hamiltonian_path_suite(directed=1)  # type: ignore[arg-type]


class TestHamiltonianPathProblemEvaluation:
    """Tests for HamiltonianPathProblem evaluation across all modes, readout, and pipeline."""

    def test_evaluate_batch_adleman_undirected_cycle_and_jit(self) -> None:
        problem = HamiltonianPathProblem()

        # Adleman's 1994 directed 7-vertex graph with unique path 0->1->2->3->4->5->6
        adleman_edges = np.array(
            [
                [0, 1],
                [0, 3],
                [0, 6],
                [1, 2],
                [1, 3],
                [2, 1],
                [2, 3],
                [3, 2],
                [3, 4],
                [4, 5],
                [4, 1],
                [5, 2],
                [5, 6],
                [6, 3],
            ],
            dtype=np.int32,
        )
        adleman = HamiltonianPathInstance(
            "adleman_1994",
            n_vars=7,
            edges=adleman_edges,
            directed=True,
            cycle=False,
            start=0,
            end=6,
        )
        all_perms = _all_permutations(7)
        ev_all = problem.evaluate_batch(adleman, all_perms)
        solved_idx = np.where(np.asarray(ev_all.is_solved))[0]
        assert solved_idx.shape == (1,)
        assert np.array_equal(all_perms[solved_idx[0]], np.arange(7, dtype=np.int32))

        # Directed vs undirected, pinned vs free, cycle vs path on 3-vertex path 0->1->2
        edges_p3 = np.array([[0, 1], [1, 2]], dtype=np.int32)
        inst_dir_st = HamiltonianPathInstance(
            "dir_st", 3, edges_p3, directed=True, cycle=False, start=0, end=2
        )
        inst_undir_free = HamiltonianPathInstance(
            "undir_free", 3, edges_p3, directed=False, cycle=False
        )
        inst_dir_cyc = HamiltonianPathInstance(
            "dir_cyc",
            3,
            np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32),
            directed=True,
            cycle=True,
        )
        assigns = np.array(
            [
                [0, 1, 2],  # forward path
                [2, 1, 0],  # reversed path
                [1, 2, 0],  # rotated cycle
                [0, 0, 0],  # all collisions
            ],
            dtype=np.int32,
        )

        # Directed pinned 0->2: n_pairs=3, n_edges=2, n_endpoints=2 -> denom 7
        r_dir = problem.evaluate_batch(inst_dir_st, assigns)
        assert np.array_equal(r_dir.is_solved, np.array([True, False, False, False]))
        assert np.allclose(
            r_dir.score, np.array([1.0, 3.0 / 7.0, 4.0 / 7.0, 1.0 / 7.0])
        )
        assert np.array_equal(r_dir.extra["collisions"], np.array([0, 0, 0, 3]))
        assert np.array_equal(r_dir.extra["edge_violations"], np.array([0, 2, 1, 2]))
        assert np.array_equal(
            r_dir.extra["endpoint_violations"], np.array([0, 2, 2, 1])
        )

        # Undirected free path: both [0,1,2] and [2,1,0] solve it
        r_undir = problem.evaluate_batch(inst_undir_free, assigns)
        assert np.array_equal(r_undir.is_solved, np.array([True, True, False, False]))
        assert np.allclose(r_undir.score, np.array([1.0, 1.0, 4.0 / 5.0, 0.0]))

        # Directed 3-cycle: [0,1,2] and [1,2,0] solve it, [2,1,0] fails all 3 directed edges
        r_cyc = problem.evaluate_batch(inst_dir_cyc, assigns)
        assert np.array_equal(r_cyc.is_solved, np.array([True, False, True, False]))
        assert np.allclose(r_cyc.score, np.array([1.0, 0.5, 1.0, 0.0]))
        assert np.array_equal(r_cyc.extra["edge_violations"], np.array([0, 3, 0, 3]))

        # JIT compatibility
        for inst, expected in (
            (inst_dir_st, r_dir),
            (inst_undir_free, r_undir),
            (inst_dir_cyc, r_cyc),
        ):
            r_jit = jax.jit(lambda a, _inst=inst: problem.evaluate_batch(_inst, a))(
                assigns
            )
            assert np.array_equal(r_jit.is_solved, expected.is_solved)
            assert np.allclose(r_jit.score, expected.score)

        # Validation & empty batch
        with pytest.raises(ValueError, match="integer dtype"):
            problem.evaluate_batch(
                inst_dir_st, np.array([[True, False, True]], dtype=bool)
            )
        with pytest.raises(ValueError, match="0 <= v < 3"):
            problem.evaluate_batch(inst_dir_st, np.array([[0, 1, 3]], dtype=np.int32))
        with pytest.raises(ValueError, match="steps"):
            problem.evaluate_batch(inst_dir_st, np.array([[0, 1]], dtype=np.int32))

        empty_res = problem.evaluate_batch(
            inst_dir_st, np.empty((0, 3), dtype=np.int32)
        )
        assert empty_res.is_solved.shape == (0,)
        assert empty_res.score.shape == (0,)
        assert empty_res.extra["endpoint_violations"].shape == (0,)

        # Half-pinned endpoint and empty graph edge cases
        inst_start_only = HamiltonianPathInstance(
            "start_only", 3, edges_p3, directed=True, start=0
        )
        r_half = problem.evaluate_batch(
            inst_start_only, np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int32)
        )
        assert np.array_equal(r_half.is_solved, np.array([True, False]))
        assert np.array_equal(r_half.extra["endpoint_violations"], np.array([0, 1]))

        inst_no_edges = HamiltonianPathInstance(
            "no_edges", 3, np.empty((0, 2), dtype=np.int32), directed=True, cycle=True
        )
        r_no_e = problem.evaluate_batch(
            inst_no_edges, np.array([[0, 1, 2]], dtype=np.int32)
        )
        assert np.array_equal(r_no_e.is_solved, np.array([False]))
        assert np.array_equal(r_no_e.extra["edge_violations"], np.array([3]))
        assert np.allclose(r_no_e.score, np.array([0.5]))

    def test_validate_readout_errors(self) -> None:
        inst = HamiltonianPathInstance(
            "ro_check", 3, np.array([[0, 1], [1, 2]], dtype=np.int32)
        )
        sys_ok = ToyMassActionHamiltonianPathCompiler().build(inst)
        problem = HamiltonianPathProblem()
        problem.validate_readout(sys_ok.readout, sys_ok.network, inst)

        with pytest.raises(ValueError, match="Expected OneHotReadout"):
            problem.validate_readout("bad", sys_ok.network, inst)
        with pytest.raises(ValueError, match="length 3"):
            problem.validate_readout(
                OneHotReadout(
                    (("s0_v0", "s0_v1"), ("s1_v0", "s1_v1"), ("s2_v0", "s2_v1"))
                ),
                sys_ok.network,
                inst,
            )

    def test_end_to_end_evaluate_submission_hard_and_soft(self) -> None:
        suite = generate_random_hamiltonian_path_suite(
            n_vars=4, n_instances=2, seed=0, planted=True
        )
        reports = mcb.evaluate_submission(
            submission=ToyMassActionHamiltonianPathCompiler(),
            problem=HamiltonianPathProblem(),
            suite=suite,
            decoder={
                "argmax": FinalArgmaxDecoder(),
                "cat_sample": FinalCategoricalRatioSoftDecoder().with_discretizer(
                    CategoricalSampler(n_samples=2)
                ),
            },
            sim_config=SimConfig(T=2.0, max_steps=100, n_replicates=4, sim_seed=0),
        )
        assert reports["argmax"].problem_name == "hamiltonian_path"
        assert reports["argmax"].summary["n_instances"] == 2
        assert reports["cat_sample"].instance_reports[0].n_assignments == 8
