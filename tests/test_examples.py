"""Smoke and correctness tests for the runnable examples in ``examples/``."""

from __future__ import annotations

import numpy as np
import pytest

from mcb import (
    BenchmarkSuite,
    SAT3Instance,
    SAT3Problem,
    SimConfig,
    SoftToHardDecoder,
    ValidationConfig,
    ValidationError,
    evaluate_submission,
    load_submission,
    resolve_decoder,
    validate_system,
)


class TestExamples:
    """Verify all example submissions, custom kinetics, and custom decoders."""

    @pytest.mark.parametrize(
        ("spec", "expected_name"),
        [
            ("examples/random_walk_sat.py:RandomWalkSATCompiler", "random_walk_sat"),
            (
                "examples/chemical_walksat.py:ChemicalWalkSATCompiler",
                "chemical_walksat",
            ),
            ("examples/custom_kinetics_sat.py:HillWalkSATCompiler", "hill_walksat"),
        ],
    )
    def test_example_submissions_load_and_validate_including_sparse_instance(
        self, spec: str, expected_name: str
    ) -> None:
        submission = load_submission(spec)
        assert submission.name == expected_name
        problem = SAT3Problem()

        # Sparse 5-variable instance with 1 clause (variables 4 and 5 are isolated)
        sparse = SAT3Instance(
            instance_id="sparse",
            n_vars=5,
            clauses=np.array([[1, -2, 3]], dtype=np.int32),
        )
        system = submission.build(sparse)
        x0_arr = validate_system(system, problem, sparse)
        assert x0_arr.shape == (system.network.n_species,)

    def test_hill_walksat_rejected_when_custom_kinetics_disallowed(
        self, small_sat3_instance: SAT3Instance
    ) -> None:
        submission = load_submission(
            "examples/custom_kinetics_sat.py:HillWalkSATCompiler"
        )
        system = submission.build(small_sat3_instance)
        with pytest.raises(ValidationError, match="non-MassAction"):
            validate_system(
                system,
                SAT3Problem(),
                small_sat3_instance,
                ValidationConfig(allow_custom_kinetics=False),
            )

    def test_chemical_walksat_solves_known_sat_instance(self) -> None:
        submission = load_submission(
            "examples/chemical_walksat.py:ChemicalWalkSATCompiler"
        )
        inst = SAT3Instance(
            instance_id="easy_sat",
            n_vars=4,
            clauses=np.array(
                [[1, 2, 3], [-1, 2, 4], [1, -3, 4], [-2, 3, 4]],
                dtype=np.int32,
            ),
        )
        suite = BenchmarkSuite(name="easy", problem_name="3sat", instances=(inst,))
        report = evaluate_submission(
            submission=submission,
            problem=SAT3Problem(),
            suite=suite,
            decoder=resolve_decoder("final_majority"),
            sim_config=SimConfig(T=40.0, max_steps=500, n_replicates=16, sim_seed=0),
        )
        assert report.instance_reports[0].solve_rate >= 0.9

    def test_custom_decoders_and_hill_walksat_end_to_end(
        self, small_sat3_instance: SAT3Instance
    ) -> None:
        submission = load_submission(
            "examples/custom_kinetics_sat.py:HillWalkSATCompiler"
        )
        suite = BenchmarkSuite(
            name="hill_suite",
            problem_name="3sat",
            instances=(small_sat3_instance,),
        )
        sim_cfg = SimConfig(T=5.0, max_steps=200, n_replicates=4, sim_seed=1)

        ens_dec = resolve_decoder(
            "examples/custom_decoder.py:EnsembleMeanSoftDecoder",
            discretizer="threshold",
        )
        assert isinstance(ens_dec, SoftToHardDecoder)
        assert ens_dec.name == "ensemble_mean+threshold"
        rep_ens = evaluate_submission(
            submission, SAT3Problem(), suite, ens_dec, sim_config=sim_cfg
        )
        assert rep_ens.instance_reports[0].n_assignments == 1

        tail_hard = resolve_decoder(
            "examples/custom_decoder.py:TailMajorityHardDecoder"
        )
        assert tail_hard.requires_trajectory is True
        rep_tail = evaluate_submission(
            submission, SAT3Problem(), suite, tail_hard, sim_config=sim_cfg
        )
        assert rep_tail.instance_reports[0].n_assignments == 4
        assert rep_tail.instance_reports[0].sim_stats.mean_steps is not None

        with pytest.raises(ValueError, match="Cannot combine a discretizer"):
            resolve_decoder(
                "examples/custom_decoder.py:TailMajorityHardDecoder",
                discretizer="threshold",
            )
