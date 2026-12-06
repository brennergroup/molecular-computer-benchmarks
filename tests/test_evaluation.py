"""Tests for end-to-end benchmark evaluation, metrics, TTS99, RNGs, and JSON I/O."""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mcb.decoding.base import Decoder
from mcb.decoding.binary import (
    FinalMajorityDecoder,
    FinalRatioSoftDecoder,
    TailMeanRatioSoftDecoder,
)
from mcb.decoding.registry import resolve_decoder
from mcb.evaluation.benchmark import evaluate_results, evaluate_submission
from mcb.evaluation.metrics import (
    build_benchmark_report,
    build_instance_report,
    compute_tts99,
)
from mcb.io.serialization import (
    load_report_dict,
    load_sat3_suite,
    load_suite,
    save_report,
    save_sat3_suite,
    save_suite,
)
from mcb.problems.base import BenchmarkSuite
from mcb.problems.graph_coloring import generate_random_graph_coloring_suite
from mcb.problems.maxcut import generate_random_maxcut_suite
from mcb.problems.sat3 import (
    SAT3Instance,
    SAT3Problem,
    SAT3Readout,
    generate_random_3sat_suite,
)
from mcb.problems.xorsat3 import generate_random_3xorsat_suite
from mcb.types import (
    BatchEvaluation,
    DecodedBatch,
    SimConfig,
    SimStats,
    ValidationConfig,
)
from tests.fixtures_submissions import (
    DeadNetworkSATCompiler,
    ToyCustomKineticsSATCompiler,
    ToyMassActionSATCompiler,
)


class _EnsembleMeanDecoder(Decoder[SAT3Readout, jax.Array]):
    """Custom ensemble decoder pooling across replicates (``replicate_ids=None``)."""

    name: str = "ensemble_mean"
    requires_trajectory: bool = False

    def decode(
        self,
        results,
        readout: SAT3Readout,
        *,
        key: jax.Array | None = None,
        T: float | None = None,
    ) -> DecodedBatch[jax.Array]:
        del key, T
        x_t, x_f = readout.extract(results)
        mean_t = jnp.mean(x_t[:, -1, :], axis=0)
        mean_f = jnp.mean(x_f[:, -1, :], axis=0)
        assignments = (mean_t > mean_f)[None, :]
        return DecodedBatch(assignments=assignments, replicate_ids=None)


class TestEndToEndEvaluation:
    """Tests for evaluate_submission across hard, soft+threshold, soft+sampler, and ensemble."""

    def test_evaluate_submission_all_decoder_modes(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_suite: BenchmarkSuite[SAT3Instance],
        toy_mass_action_compiler: ToyMassActionSATCompiler,
        toy_custom_kinetics_compiler: ToyCustomKineticsSATCompiler,
    ) -> None:
        sim_cfg = SimConfig(T=2.0, max_steps=100, n_replicates=4, sim_seed=3)
        single_suite = BenchmarkSuite(
            name="single_mode",
            problem_name="3sat",
            instances=(small_sat3_suite.instances[0],),
        )

        # 1. Hard decoder (multi-instance suite)
        rep_hard = evaluate_submission(
            submission=toy_mass_action_compiler,
            problem=sat3_problem,
            suite=small_sat3_suite,
            decoder=FinalMajorityDecoder(),
            sim_config=sim_cfg,
        )
        assert rep_hard.submission_name == "toy_mass_action"
        assert rep_hard.decoder_name == "final_majority"
        assert len(rep_hard.instance_reports) == len(small_sat3_suite.instances)
        assert all(r.n_assignments == 4 for r in rep_hard.instance_reports)

        # 2. Soft + threshold
        dec_thresh = resolve_decoder("final_ratio", discretizer="threshold")
        rep_thresh = evaluate_submission(
            submission=toy_custom_kinetics_compiler,
            problem=sat3_problem,
            suite=single_suite,
            decoder=dec_thresh,
            sim_config=sim_cfg,
        )
        assert rep_thresh.decoder_name == "final_ratio+threshold"
        assert all(r.n_assignments == 4 for r in rep_thresh.instance_reports)

        # 3. Soft + sampler (TailMeanRatioSoftDecoder auto-enables trajectory)
        dec_samp = resolve_decoder("tail_mean_ratio", discretizer="sample", n_samples=3)
        assert dec_samp.requires_trajectory is True
        rep_samp = evaluate_submission(
            submission=toy_mass_action_compiler,
            problem=sat3_problem,
            suite=single_suite,
            decoder=dec_samp,
            sim_config=sim_cfg,
            decode_seed=5,
        )
        assert rep_samp.decoder_name == "tail_mean_ratio+sample"
        assert all(r.n_assignments == 12 for r in rep_samp.instance_reports)
        assert all(
            r.sim_stats.mean_steps is not None for r in rep_samp.instance_reports
        )

        # 4. Custom ensemble decoder (replicate_ids=None)
        rep_ens = evaluate_submission(
            submission=toy_mass_action_compiler,
            problem=sat3_problem,
            suite=single_suite,
            decoder=_EnsembleMeanDecoder(),
            sim_config=sim_cfg,
        )
        assert rep_ens.decoder_name == "ensemble_mean"
        assert all(r.n_assignments == 1 for r in rep_ens.instance_reports)

        # Verify soft decoders themselves instantiate cleanly
        assert isinstance(FinalRatioSoftDecoder().name, str)
        assert isinstance(TailMeanRatioSoftDecoder().name, str)


class TestAbstentionAndTTS99:
    """Tests for unconditional abstention scoring and fair TTS99 calculations."""

    def test_abstention_cannot_inflate_mean_score_or_solve_rate(
        self, small_sat3_instance: SAT3Instance
    ) -> None:
        sim_cfg = SimConfig(T=10.0, max_steps=100, n_replicates=4)
        sim_stats = SimStats(
            n_species=6,
            n_reactions=6,
            total_initial_molecules=30.0,
            n_replicates=4,
            overflow_rate=0.0,
            mean_final_time=10.0,
            mean_steps=None,
            wall_time_s=0.01,
        )
        assigns = np.zeros((4, 3), dtype=bool)

        # 1 valid solved (score=1.0), 3 invalid (even with high raw score=1.0, 0.9, 0.8)
        decoded_partial = DecodedBatch(
            assignments=assigns,
            replicate_ids=np.arange(4),
            valid=np.array([True, False, False, False]),
        )
        eval_partial = BatchEvaluation(
            is_solved=np.array([True, True, False, False]),
            score=np.array([1.0, 1.0, 0.9, 0.8]),
        )
        report = build_instance_report(
            small_sat3_instance, sim_stats, sim_cfg, decoded_partial, eval_partial
        )
        assert report.valid_rate == pytest.approx(0.25)
        assert report.solve_rate == pytest.approx(0.25)
        assert report.mean_score == pytest.approx(0.25)  # (1.0 + 0 + 0 + 0) / 4
        assert report.mean_score_valid == pytest.approx(1.0)
        assert report.best_score == pytest.approx(1.0)

        # 0 valid assignments -> mean_score_valid is None, best_score == 0.0, tts99 is None
        decoded_none_valid = DecodedBatch(
            assignments=assigns,
            replicate_ids=np.arange(4),
            valid=np.zeros(4, dtype=bool),
        )
        report_none = build_instance_report(
            small_sat3_instance, sim_stats, sim_cfg, decoded_none_valid, eval_partial
        )
        assert report_none.valid_rate == 0.0
        assert report_none.solve_rate == 0.0
        assert report_none.mean_score == 0.0
        assert report_none.mean_score_valid is None
        assert report_none.best_score == 0.0
        assert report_none.tts99 is None

    def test_dead_network_invalid_ties_end_to_end_abstention(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        dead_network_compiler: DeadNetworkSATCompiler,
    ) -> None:
        suite = BenchmarkSuite(
            name="dead_suite",
            problem_name="3sat",
            instances=(small_sat3_instance,),
        )
        report = evaluate_submission(
            submission=dead_network_compiler,
            problem=sat3_problem,
            suite=suite,
            decoder=FinalMajorityDecoder(tie_policy="invalid"),
            sim_config=SimConfig(T=5.0, max_steps=10, n_replicates=4, sim_seed=0),
        )
        inst_rep = report.instance_reports[0]
        assert inst_rep.valid_rate == 0.0
        assert inst_rep.solve_rate == 0.0
        assert inst_rep.mean_score == 0.0
        assert inst_rep.mean_score_valid is None
        assert inst_rep.best_score == 0.0
        assert inst_rep.tts99 is None

    def test_tts99_formula_and_ensemble_scaling(
        self, small_sat3_instance: SAT3Instance
    ) -> None:
        assert compute_tts99(0.0, 10.0) is None
        assert compute_tts99(-0.5, 10.0) is None
        assert compute_tts99(1.0, 10.0) == 10.0
        with pytest.raises(ValueError, match="finite"):
            compute_tts99(float("nan"), 10.0)
        with pytest.raises(ValueError, match="time_per_run"):
            compute_tts99(0.5, -1.0)
        with pytest.raises(ValueError, match="time_per_run"):
            compute_tts99(0.5, 0.0)
        expected_half = 10.0 * math.ceil(math.log(0.01) / math.log(0.5))
        assert compute_tts99(0.5, 10.0) == pytest.approx(expected_half)

        sim_cfg = SimConfig(T=12.0, max_steps=100, n_replicates=5)
        sim_stats = SimStats(
            n_species=6,
            n_reactions=6,
            total_initial_molecules=30.0,
            n_replicates=5,
            overflow_rate=0.0,
            mean_final_time=12.0,
            mean_steps=None,
            wall_time_s=0.01,
        )
        # Per-replicate (replicate_ids != None): effective_time = T = 12.0
        rep_per = build_instance_report(
            small_sat3_instance,
            sim_stats,
            sim_cfg,
            DecodedBatch(
                assignments=np.ones((5, 3), dtype=bool),
                replicate_ids=np.arange(5),
            ),
            BatchEvaluation(
                is_solved=np.ones(5, dtype=bool),
                score=np.ones(5, dtype=np.float64),
            ),
        )
        assert rep_per.tts99 == pytest.approx(12.0)

        # Ensemble (replicate_ids=None): effective_time = n_replicates * T = 60.0
        rep_ens = build_instance_report(
            small_sat3_instance,
            sim_stats,
            sim_cfg,
            DecodedBatch(assignments=np.ones((1, 3), dtype=bool), replicate_ids=None),
            BatchEvaluation(
                is_solved=np.ones(1, dtype=bool),
                score=np.ones(1, dtype=np.float64),
            ),
        )
        assert rep_ens.tts99 == pytest.approx(60.0)


class TestRNGIndependenceAndSerialization:
    """Tests for per-instance RNG independence and JSON roundtrips."""

    def test_per_instance_rng_independence_on_identical_instances(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        toy_mass_action_compiler: ToyMassActionSATCompiler,
    ) -> None:
        inst_0 = SAT3Instance(
            instance_id="clone_0",
            n_vars=small_sat3_instance.n_vars,
            clauses=small_sat3_instance.clauses.copy(),
        )
        inst_1 = SAT3Instance(
            instance_id="clone_1",
            n_vars=small_sat3_instance.n_vars,
            clauses=small_sat3_instance.clauses.copy(),
        )
        suite = BenchmarkSuite(
            name="clones",
            problem_name="3sat",
            instances=(inst_0, inst_1),
        )
        sim_cfg = SimConfig(T=5.0, max_steps=200, n_replicates=16, sim_seed=11)
        dec = FinalMajorityDecoder(tie_policy="random")

        rep_a = evaluate_submission(
            toy_mass_action_compiler,
            sat3_problem,
            suite,
            dec,
            sim_config=sim_cfg,
            decode_seed=22,
        )
        rep_b = evaluate_submission(
            toy_mass_action_compiler,
            sat3_problem,
            suite,
            dec,
            sim_config=sim_cfg,
            decode_seed=22,
        )

        # Deterministic across identical runs
        assert (
            rep_a.instance_reports[0].solve_rate == rep_b.instance_reports[0].solve_rate
        )
        assert (
            rep_a.instance_reports[1].solve_rate == rep_b.instance_reports[1].solve_rate
        )
        # Distinct RNG streams per instance index (trajectory times/scores differ)
        assert (
            rep_a.instance_reports[0].sim_stats.mean_final_time
            != rep_a.instance_reports[1].sim_stats.mean_final_time
            or rep_a.instance_reports[0].mean_score
            != rep_a.instance_reports[1].mean_score
            or rep_a.instance_reports[0].solve_rate
            != rep_a.instance_reports[1].solve_rate
        )

    def test_json_report_and_suite_roundtrips(
        self,
        tmp_path: Path,
        sat3_problem: SAT3Problem,
        small_sat3_suite: BenchmarkSuite[SAT3Instance],
        toy_mass_action_compiler: ToyMassActionSATCompiler,
    ) -> None:
        suite_path = tmp_path / "suite.json"
        save_sat3_suite(small_sat3_suite, suite_path)
        loaded_suite = load_sat3_suite(suite_path)
        assert loaded_suite.name == small_sat3_suite.name
        assert loaded_suite.problem_name == small_sat3_suite.problem_name
        assert loaded_suite.metadata == small_sat3_suite.metadata
        for orig, loaded in zip(
            small_sat3_suite.instances, loaded_suite.instances, strict=True
        ):
            assert orig.instance_id == loaded.instance_id
            assert orig.n_vars == loaded.n_vars
            assert np.array_equal(orig.clauses, loaded.clauses)

        report = evaluate_submission(
            submission=toy_mass_action_compiler,
            problem=sat3_problem,
            suite=loaded_suite,
            decoder=FinalMajorityDecoder(),
            sim_config=SimConfig(T=1.0, max_steps=50, n_replicates=3, sim_seed=0),
            validation_config=ValidationConfig(),
        )
        report_path = tmp_path / "report.json"
        save_report(report, report_path)
        report_dict = load_report_dict(report_path)

        assert report_dict["problem_name"] == "3sat"
        assert report_dict["suite_name"] == small_sat3_suite.name
        assert report_dict["submission_name"] == "toy_mass_action"
        assert report_dict["decoder_name"] == "final_majority"
        assert len(report_dict["instance_reports"]) == len(small_sat3_suite.instances)
        assert report_dict["summary"]["n_instances"] == len(small_sat3_suite.instances)

    def test_decoupled_evaluate_results_network_submission_and_multi_decoder(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
    ) -> None:
        from mcb.simulation.runner import simulate_system
        from mcb.submissions import NetworkSubmission
        from mcb.validation.checks import validate_system
        from tests.fixtures_submissions import make_simple_binary_network

        # 1. Decoupled simulate_system + evaluate_results (with and without sim_stats)
        # Use unbiased network + stochastic sampler so exact RNG seed parity matters.
        net, readout = make_simple_binary_network(
            n_vars=small_sat3_instance.n_vars, k_true=1.0, k_false=1.0
        )
        net_sub = NetworkSubmission(
            network=net,
            readout=readout,
            x0=lambda inst: {sp: float(inst.n_vars) for sp in net.species},
            name="trained_fixed_net",
        )
        suite = BenchmarkSuite(
            name="decoupled_suite",
            problem_name="3sat",
            instances=(small_sat3_instance,),
        )
        sim_cfg = SimConfig(
            T=3.0, max_steps=40, n_replicates=4, sim_seed=7, save_trajectory=True
        )
        dec_final = FinalMajorityDecoder()
        dec_tail = resolve_decoder("tail_mean_ratio", discretizer="sample", n_samples=3)

        system = net_sub.build(small_sat3_instance)
        validate_system(system, sat3_problem, small_sat3_instance)
        inst_sim_key = jax.random.fold_in(jax.random.PRNGKey(sim_cfg.sim_seed), 0)
        inst_decode_key = jax.random.fold_in(jax.random.PRNGKey(5), 0)
        results, sim_stats = simulate_system(system, sim_cfg, key=inst_sim_key)

        rep_from_results = evaluate_results(
            results,
            system.readout,
            sat3_problem,
            small_sat3_instance,
            dec_tail,
            sim_cfg,
            sim_stats,
            key=inst_decode_key,
        )
        rep_fallback = evaluate_results(
            results,
            system.readout,
            sat3_problem,
            small_sat3_instance,
            dec_tail,
            sim_cfg,
            key=inst_decode_key,
        )
        assert rep_fallback.solve_rate == rep_from_results.solve_rate
        assert rep_fallback.mean_score == rep_from_results.mean_score
        assert rep_fallback.sim_stats.wall_time_s == 0.0
        assert rep_fallback.sim_stats.n_replicates == sim_cfg.n_replicates

        bench_manual = build_benchmark_report(
            [rep_from_results],
            problem_name=sat3_problem.name,
            suite_name=suite.name,
            submission_name=net_sub.name,
            decoder_name=dec_tail.name,
            sim_config=sim_cfg,
        )
        rep_single_tail = evaluate_submission(
            submission=net_sub,
            problem=sat3_problem,
            suite=suite,
            decoder=dec_tail,
            sim_config=sim_cfg,
            decode_seed=5,
        )
        assert (
            rep_single_tail.instance_reports[0].solve_rate
            == rep_from_results.solve_rate
        )
        assert (
            rep_single_tail.instance_reports[0].mean_score
            == rep_from_results.mean_score
        )

        # 2. Multi-decoder evaluate_submission on NetworkSubmission matches single/decoupled bit-for-bit
        reports_seq = evaluate_submission(
            submission=net_sub,
            problem=sat3_problem,
            suite=suite,
            decoder=[dec_final, dec_tail],
            sim_config=sim_cfg,
            decode_seed=5,
        )
        assert set(reports_seq) == {dec_final.name, dec_tail.name}
        assert (
            reports_seq[dec_tail.name].summary["mean_solve_rate"]
            == bench_manual.summary["mean_solve_rate"]
        )
        assert (
            reports_seq[dec_tail.name].summary["mean_score"]
            == bench_manual.summary["mean_score"]
        )
        assert (
            reports_seq[dec_tail.name].instance_reports[0].sim_stats.mean_steps
            is not None
        )

        reports_map = evaluate_submission(
            submission=net_sub,
            problem=sat3_problem,
            suite=suite,
            decoder={"a": dec_final, "b": dec_final},
            sim_config=sim_cfg,
            decode_seed=5,
        )
        assert set(reports_map) == {"a", "b"}
        assert (
            reports_map["a"].summary["mean_solve_rate"]
            == reports_map["b"].summary["mean_solve_rate"]
        )

        # 3. Trajectory decoder fails fast on endpoint-only results
        fast_cfg = SimConfig(T=2.0, max_steps=40, n_replicates=4, sim_seed=7)
        fast_res, fast_stats = simulate_system(system, fast_cfg)
        with pytest.raises(ValueError, match="requires full trajectories"):
            evaluate_results(
                fast_res,
                system.readout,
                sat3_problem,
                small_sat3_instance,
                dec_tail,
                fast_cfg,
                fast_stats,
            )

        # 4. Multi-decoder validation errors
        with pytest.raises(ValueError, match="must not be empty"):
            evaluate_submission(net_sub, sat3_problem, suite, [])
        with pytest.raises(ValueError, match="must not be empty"):
            evaluate_submission(net_sub, sat3_problem, suite, {})
        with pytest.raises(ValueError, match="Duplicate decoder name"):
            evaluate_submission(net_sub, sat3_problem, suite, [dec_final, dec_final])
        with pytest.raises(TypeError, match="SoftDecoder"):
            evaluate_submission(
                net_sub,
                sat3_problem,
                suite,
                [FinalRatioSoftDecoder()],  # type: ignore[list-item]
            )

        # 5. Unbatched raw stochsimsolve results work directly in evaluate_results(sim_stats=None)
        import stochastix as stx

        raw_x0 = jnp.full((net.n_species,), float(small_sat3_instance.n_vars))
        raw_res = stx.stochsimsolve(
            jax.random.PRNGKey(0),
            net,
            raw_x0,
            T=2.0,
            max_steps=30,
            solver=stx.DirectMethod(),
            save_trajectory=True,
        )
        raw_cfg = SimConfig(T=2.0, max_steps=30, n_replicates=1)
        raw_rep_final = evaluate_results(
            raw_res, readout, sat3_problem, small_sat3_instance, dec_final, raw_cfg
        )
        raw_rep_tail = evaluate_results(
            raw_res,
            readout,
            sat3_problem,
            small_sat3_instance,
            resolve_decoder("tail_mean_ratio", discretizer="threshold"),
            raw_cfg,
        )
        assert raw_rep_final.sim_stats.n_replicates == 1
        assert raw_rep_final.n_assignments == 1
        assert raw_rep_tail.n_assignments == 1

        # Fallback SimStats infers n_reactions from reaction_weights when propensities=None
        raw_weights_res = stx.stochsimsolve(
            jax.random.PRNGKey(0),
            net,
            raw_x0,
            T=2.0,
            max_steps=30,
            solver=stx.DifferentiableDirect(),
            save_trajectory=True,
            save_propensities=False,
            save_reaction_weights=True,
        )
        raw_weights_rep = evaluate_results(
            raw_weights_res,
            readout,
            sat3_problem,
            small_sat3_instance,
            dec_final,
            raw_cfg,
        )
        assert raw_weights_rep.sim_stats.n_reactions == net.n_reactions

        with pytest.raises(TypeError, match="JAX PRNG key"):
            evaluate_results(
                raw_res,
                readout,
                sat3_problem,
                small_sat3_instance,
                dec_final,
                raw_cfg,
                key="not_a_key",  # type: ignore[arg-type]
            )

        # 6. Blank suite.name fails fast before submission.build is invoked
        from mcb.submissions import FunctionSubmission

        called = False

        def _never_called(inst):
            nonlocal called
            called = True
            return net_sub.build(inst)

        empty_name_suite = BenchmarkSuite(
            name="  ",
            problem_name="3sat",
            instances=(small_sat3_instance,),
        )
        with pytest.raises(ValueError, match="suite"):
            evaluate_submission(
                FunctionSubmission(_never_called, name="spy"),
                sat3_problem,
                empty_name_suite,
                dec_final,
            )
        assert not called

    def test_evaluation_and_serialization_validation_guards(
        self,
        tmp_path: Path,
        sat3_problem: SAT3Problem,
        small_sat3_suite: BenchmarkSuite[SAT3Instance],
        toy_mass_action_compiler: ToyMassActionSATCompiler,
    ) -> None:
        bad_suite = BenchmarkSuite(
            name="wrong_problem",
            problem_name="maxcut",
            instances=small_sat3_suite.instances,
        )
        with pytest.raises(ValueError, match="problem_name"):
            evaluate_submission(
                toy_mass_action_compiler,
                sat3_problem,
                bad_suite,
                FinalMajorityDecoder(),
            )

        bad_json = tmp_path / "bad_suite.json"
        bad_json.write_text(
            '{"name": "bad", "problem_name": "3sat", "instances": [{"instance_id": "x", "n_vars": 3, "clauses": [[1.5, 2, 3]]}]}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="integer dtype"):
            load_sat3_suite(bad_json)

    def test_generic_suite_serialization_roundtrips_and_errors(
        self, tmp_path: Path
    ) -> None:
        sat_suite = generate_random_3sat_suite(
            n_vars=4, alpha=2.0, n_instances=2, seed=1
        )
        xor_suite = generate_random_3xorsat_suite(
            n_vars=4, alpha=1.0, n_instances=2, seed=2
        )
        mc_weighted = generate_random_maxcut_suite(
            n_vars=4, edge_prob=0.6, n_instances=2, seed=3, weighted=True
        )
        mc_no_opt = generate_random_maxcut_suite(
            n_vars=4, edge_prob=0.5, n_instances=2, seed=4, compute_optimal=False
        )
        gc_suite = generate_random_graph_coloring_suite(
            n_vars=4, n_colors=3, edge_prob=0.5, n_instances=2, seed=5
        )

        # 3-SAT
        sat_path = tmp_path / "sat.json"
        save_suite(sat_suite, sat_path)
        sat_loaded = load_suite(sat_path)
        assert sat_loaded.problem_name == "3sat"
        assert sat_loaded.metadata == sat_suite.metadata
        for a, b in zip(sat_suite.instances, sat_loaded.instances, strict=True):
            assert np.array_equal(a.clauses, b.clauses)

        # 3-XORSAT
        xor_path = tmp_path / "xor.json"
        save_suite(xor_suite, xor_path)
        xor_loaded = load_suite(xor_path)
        assert xor_loaded.problem_name == "3xorsat"
        assert xor_loaded.metadata == xor_suite.metadata
        for a, b in zip(xor_suite.instances, xor_loaded.instances, strict=True):
            assert np.array_equal(a.clauses, b.clauses)
            assert np.array_equal(a.rhs, b.rhs)

        # Max-Cut (weighted with optimal_cut + unweighted with optimal_cut=None)
        mc_w_path = tmp_path / "mc_w.json"
        save_suite(mc_weighted, mc_w_path)
        mc_w_loaded = load_suite(mc_w_path)
        assert mc_w_loaded.problem_name == "maxcut"
        for a, b in zip(mc_weighted.instances, mc_w_loaded.instances, strict=True):
            assert np.array_equal(a.edges, b.edges)
            assert a.weights is not None and b.weights is not None
            assert np.allclose(a.weights, b.weights)
            assert a.optimal_cut == pytest.approx(b.optimal_cut)

        mc_n_path = tmp_path / "mc_n.json"
        save_suite(mc_no_opt, mc_n_path)
        mc_n_loaded = load_suite(mc_n_path)
        assert all(inst.optimal_cut is None for inst in mc_n_loaded.instances)

        # Graph Coloring
        gc_path = tmp_path / "gc.json"
        save_suite(gc_suite, gc_path)
        gc_loaded = load_suite(gc_path)
        assert gc_loaded.problem_name == "graph_coloring"
        assert gc_loaded.metadata == gc_suite.metadata
        for a, b in zip(gc_suite.instances, gc_loaded.instances, strict=True):
            assert a.n_colors == b.n_colors
            assert np.array_equal(a.edges, b.edges)

        # Error cases: unknown problem_name and mismatched load_sat3_suite
        with pytest.raises(ValueError, match="Unsupported suite problem_name"):
            save_suite(
                BenchmarkSuite("bad", "unknown_prob", ()),
                tmp_path / "unknown.json",
            )
        unknown_json = tmp_path / "unknown_load.json"
        unknown_json.write_text(
            '{"name": "u", "problem_name": "unknown_prob", "instances": []}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Unsupported suite problem_name"):
            load_suite(unknown_json)
        with pytest.raises(ValueError, match="Expected problem_name='3sat'"):
            load_sat3_suite(xor_path)
        with pytest.raises(TypeError, match="BenchmarkSuite"):
            save_suite("not_a_suite", tmp_path / "bad.json")  # type: ignore[arg-type]

        bad_name_json = tmp_path / "bad_name.json"
        bad_name_json.write_text(
            '{"name": 123, "problem_name": "3sat", "instances": []}',
            encoding="utf-8",
        )
        with pytest.raises(TypeError, match="'name' must be a string"):
            load_suite(bad_name_json)

        bad_prob_json = tmp_path / "bad_prob.json"
        bad_prob_json.write_text(
            '{"name": "ok", "problem_name": 42, "instances": []}',
            encoding="utf-8",
        )
        with pytest.raises(TypeError, match="'problem_name' must be a string"):
            load_suite(bad_prob_json)

        bad_inst_id_json = tmp_path / "bad_inst_id.json"
        bad_inst_id_json.write_text(
            '{"name": "ok", "problem_name": "3sat", "instances": [{"instance_id": 7, "n_vars": 3, "clauses": []}]}',
            encoding="utf-8",
        )
        with pytest.raises(TypeError, match="instance_id must be a string"):
            load_suite(bad_inst_id_json)
