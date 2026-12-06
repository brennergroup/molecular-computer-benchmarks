"""CLI integration tests for ``mcb.cli.main`` and console script entrypoint."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mcb.cli import main as cli_main
from mcb.io.serialization import load_report_dict, load_sat3_suite, load_suite

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_mcb(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    capsys.readouterr()
    rc = cli_main(list(args))
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


class TestCLIIntegration:
    """End-to-end tests for all mcb CLI subcommands."""

    def test_cli_entrypoint_subprocess_smoke(self) -> None:
        proc = subprocess.run(
            [
                "uv",
                "run",
                "mcb",
                "eval",
                "3sat",
                "--submission",
                "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
                "--n-vars",
                "3",
                "--n-instances",
                "1",
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "Validated 1 instance(s)" in proc.stdout

    def test_list_decoders(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc, out, err = _run_mcb(capsys, "list-decoders")
        assert rc == 0, err
        assert "final_majority" in out
        assert "final_ratio" in out
        assert "tail_mean_ratio" in out
        assert "final_argmax" in out
        assert "final_categorical_ratio" in out
        assert "tail_mean_categorical_ratio" in out

    def test_generate_suite_roundtrip(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        suite_path = tmp_path / "cli_suite.json"
        rc, _, err = _run_mcb(
            capsys,
            "generate-suite",
            "3sat",
            "--n-vars",
            "4",
            "--alpha",
            "2.0",
            "--n-instances",
            "3",
            "--suite-seed",
            "9",
            "--name",
            "cli_test_suite",
            "--output",
            str(suite_path),
        )
        assert rc == 0, err
        assert suite_path.is_file()

        suite = load_sat3_suite(suite_path)
        assert suite.name == "cli_test_suite"
        assert suite.problem_name == "3sat"
        assert suite.metadata["planted"] is False
        assert len(suite.instances) == 3
        assert all(inst.n_vars == 4 and inst.n_clauses == 8 for inst in suite.instances)

        planted_sat_path = tmp_path / "cli_sat_planted.json"
        rc_p, _, err_p = _run_mcb(
            capsys,
            "generate-suite",
            "3sat",
            "--n-vars",
            "5",
            "--alpha",
            "6.0",
            "--n-instances",
            "2",
            "--suite-seed",
            "4",
            "--planted",
            "--output",
            str(planted_sat_path),
        )
        assert rc_p == 0, err_p
        planted_sat_suite = load_sat3_suite(planted_sat_path)
        assert planted_sat_suite.metadata["planted"] is True
        assert planted_sat_suite.name.endswith("_planted")

    def test_dry_run_pass_and_fail(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        out_path = tmp_path / "should_not_exist.json"
        rc_ok, out_ok, err_ok = _run_mcb(
            capsys,
            "eval",
            "3sat",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
            "--n-vars",
            "3",
            "--n-instances",
            "2",
            "--dry-run",
            "--output",
            str(out_path),
        )
        assert rc_ok == 0, err_ok
        assert "Validated 2 instance(s)" in out_ok
        assert not out_path.exists()

        rc_bad, _, err_bad = _run_mcb(
            capsys,
            "eval",
            "3sat",
            "--submission",
            "tests/fixtures_submissions.py:InvalidNegativeX0SATCompiler",
            "--n-vars",
            "3",
            "--n-instances",
            "1",
            "--dry-run",
        )
        assert rc_bad != 0
        assert "Error:" in err_bad

        rc_cap, _, err_cap = _run_mcb(
            capsys,
            "eval",
            "3sat",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
            "--n-vars",
            "3",
            "--n-instances",
            "1",
            "--max-species",
            "2",
            "--dry-run",
        )
        assert rc_cap != 0
        assert "max_species" in err_cap

        # --dry-run also validates decoder + discretizer compatibility
        rc_dec, _, err_dec = _run_mcb(
            capsys,
            "eval",
            "3sat",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
            "--n-vars",
            "3",
            "--n-instances",
            "1",
            "--decoder",
            "final_majority",
            "--discretizer",
            "threshold",
            "--dry-run",
        )
        assert rc_dec != 0
        assert "Cannot combine a discretizer" in err_dec

    def test_eval_mass_action_hard_and_soft_sampler_with_suite_file(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        suite_path = tmp_path / "eval_suite.json"
        rc_gen, _, err_gen = _run_mcb(
            capsys,
            "generate-suite",
            "3sat",
            "--n-vars",
            "3",
            "--alpha",
            "2.0",
            "--n-instances",
            "2",
            "--suite-seed",
            "1",
            "--output",
            str(suite_path),
        )
        assert rc_gen == 0, err_gen

        # Hard decoder
        report_hard_path = tmp_path / "report_hard.json"
        rc_hard, out_hard, err_hard = _run_mcb(
            capsys,
            "eval",
            "suite",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
            "--suite-file",
            str(suite_path),
            "--n-replicates",
            "4",
            "--T",
            "2.0",
            "--max-steps",
            "100",
            "--decoder",
            "final_majority",
            "--output",
            str(report_hard_path),
        )
        assert rc_hard == 0, err_hard
        assert "Submission:" in out_hard
        assert report_hard_path.is_file()

        hard_dict = load_report_dict(report_hard_path)
        assert hard_dict["problem_name"] == "3sat"
        assert hard_dict["submission_name"] == "toy_mass_action"
        assert hard_dict["decoder_name"] == "final_majority"
        assert hard_dict["summary"]["n_instances"] == 2
        assert len(hard_dict["instance_reports"]) == 2
        for inst_rep in hard_dict["instance_reports"]:
            assert inst_rep["n_assignments"] == 4
            assert "sim_stats" in inst_rep
            assert inst_rep["sim_stats"]["n_replicates"] == 4

        # Soft + sampler decoder
        report_soft_path = tmp_path / "report_soft.json"
        rc_soft, _, err_soft = _run_mcb(
            capsys,
            "eval",
            "suite",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
            "--suite-file",
            str(suite_path),
            "--n-replicates",
            "3",
            "--T",
            "2.0",
            "--max-steps",
            "100",
            "--decoder",
            "tail_mean_ratio",
            "--discretizer",
            "sample",
            "--n-decode-samples",
            "2",
            "--output",
            str(report_soft_path),
        )
        assert rc_soft == 0, err_soft
        soft_dict = load_report_dict(report_soft_path)
        assert soft_dict["decoder_name"] == "tail_mean_ratio+sample"
        assert all(r["n_assignments"] == 6 for r in soft_dict["instance_reports"])
        assert all(
            r["sim_stats"]["mean_steps"] is not None
            for r in soft_dict["instance_reports"]
        )

    def test_eval_custom_kinetics_and_hard_discretizer_error(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        report_path = tmp_path / "report_custom.json"
        rc, out, err = _run_mcb(
            capsys,
            "eval",
            "3sat",
            "--submission",
            "tests/fixtures_submissions.py:ToyCustomKineticsSATCompiler",
            "--n-vars",
            "3",
            "--alpha",
            "2.0",
            "--n-instances",
            "1",
            "--n-replicates",
            "4",
            "--T",
            "2.0",
            "--max-steps",
            "100",
            "--decoder",
            "final_ratio",
            "--discretizer",
            "threshold",
            "--output",
            str(report_path),
            "--quiet",
        )
        assert rc == 0, err
        assert out == ""
        data = load_report_dict(report_path)
        assert data["submission_name"] == "toy_custom_kinetics"
        assert data["decoder_name"] == "final_ratio+threshold"
        assert set(data.keys()) == {
            "problem_name",
            "suite_name",
            "submission_name",
            "decoder_name",
            "sim_config",
            "validation_config",
            "instance_reports",
            "summary",
        }
        assert set(data["summary"].keys()) >= {
            "n_instances",
            "mean_solve_rate",
            "median_solve_rate",
            "instances_solved_rate",
            "mean_score",
            "mean_best_score",
            "mean_valid_rate",
            "mean_overflow_rate",
            "total_wall_time_s",
        }

        # Combining hard decoder with --discretizer should fail with exit code != 0
        rc_err, _, err_msg = _run_mcb(
            capsys,
            "eval",
            "3sat",
            "--submission",
            "tests/fixtures_submissions.py:ToyCustomKineticsSATCompiler",
            "--n-vars",
            "3",
            "--n-instances",
            "1",
            "--decoder",
            "final_majority",
            "--discretizer",
            "threshold",
        )
        assert rc_err != 0
        assert "Cannot combine a discretizer" in err_msg

    def test_cli_xorsat3_maxcut_and_graph_coloring_workflows(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        # 1. 3-XORSAT: default unplanted + alpha=0.75, plus explicit --planted
        xor_def_path = tmp_path / "xor_def_suite.json"
        rc, _, err = _run_mcb(
            capsys,
            "generate-suite",
            "3xorsat",
            "--n-vars",
            "4",
            "--n-instances",
            "2",
            "--suite-seed",
            "3",
            "--output",
            str(xor_def_path),
        )
        assert rc == 0, err
        xor_def_suite = load_suite(xor_def_path)
        assert xor_def_suite.metadata["alpha"] == 0.75
        assert xor_def_suite.metadata["planted"] is False

        xor_suite_path = tmp_path / "xor_suite.json"
        rc, _, err = _run_mcb(
            capsys,
            "generate-suite",
            "3xorsat",
            "--n-vars",
            "4",
            "--alpha",
            "1.0",
            "--n-instances",
            "2",
            "--suite-seed",
            "3",
            "--planted",
            "--output",
            str(xor_suite_path),
        )
        assert rc == 0, err
        xor_suite = load_suite(xor_suite_path)
        assert xor_suite.problem_name == "3xorsat"
        assert xor_suite.metadata["planted"] is True
        assert len(xor_suite.instances) == 2

        rc, out, err = _run_mcb(
            capsys,
            "eval",
            "suite",
            "--problem",
            "3xorsat",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionDualRailCompiler",
            "--suite-file",
            str(xor_suite_path),
            "--dry-run",
        )
        assert rc == 0, err
        assert "Validated 2 instance(s)" in out

        xor_rep_path = tmp_path / "xor_report.json"
        rc, _, err = _run_mcb(
            capsys,
            "eval",
            "3xorsat",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionDualRailCompiler",
            "--n-vars",
            "4",
            "--alpha",
            "1.0",
            "--n-instances",
            "2",
            "--n-replicates",
            "3",
            "--T",
            "1.0",
            "--max-steps",
            "50",
            "--output",
            str(xor_rep_path),
            "--quiet",
        )
        assert rc == 0, err
        assert load_report_dict(xor_rep_path)["problem_name"] == "3xorsat"

        # 2. Weighted Max-Cut: generate-suite -> inline eval
        mc_suite_path = tmp_path / "mc_suite.json"
        rc, _, err = _run_mcb(
            capsys,
            "generate-suite",
            "maxcut",
            "--n-vars",
            "4",
            "--edge-prob",
            "0.6",
            "--weighted",
            "--n-instances",
            "2",
            "--suite-seed",
            "4",
            "--output",
            str(mc_suite_path),
        )
        assert rc == 0, err
        mc_suite = load_suite(mc_suite_path)
        assert mc_suite.problem_name == "maxcut"
        assert all(inst.optimal_cut is not None for inst in mc_suite.instances)

        mc_rep_path = tmp_path / "mc_report.json"
        rc, _, err = _run_mcb(
            capsys,
            "eval",
            "maxcut",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionDualRailCompiler",
            "--n-vars",
            "4",
            "--edge-prob",
            "0.6",
            "--weighted",
            "--n-instances",
            "2",
            "--n-replicates",
            "3",
            "--T",
            "1.0",
            "--max-steps",
            "50",
            "--output",
            str(mc_rep_path),
            "--quiet",
        )
        assert rc == 0, err
        assert load_report_dict(mc_rep_path)["problem_name"] == "maxcut"

        # 3. Graph k-Coloring: defaults (avg_degree=3.5, unplanted), --avg-degree, --edge-prob, --planted
        gc_def_path = tmp_path / "gc_def_suite.json"
        rc, _, err = _run_mcb(
            capsys,
            "generate-suite",
            "graph_coloring",
            "--n-vars",
            "6",
            "--n-instances",
            "2",
            "--suite-seed",
            "5",
            "--output",
            str(gc_def_path),
        )
        assert rc == 0, err
        gc_def_suite = load_suite(gc_def_path)
        assert gc_def_suite.metadata["avg_degree"] == 3.5
        assert gc_def_suite.metadata["edge_prob"] is None
        assert gc_def_suite.metadata["planted"] is False

        gc_deg_path = tmp_path / "gc_deg_suite.json"
        rc, _, err = _run_mcb(
            capsys,
            "generate-suite",
            "graph_coloring",
            "--n-vars",
            "6",
            "--avg-degree",
            "4.0",
            "--planted",
            "--n-instances",
            "2",
            "--suite-seed",
            "5",
            "--output",
            str(gc_deg_path),
        )
        assert rc == 0, err
        gc_deg_suite = load_suite(gc_deg_path)
        assert gc_deg_suite.metadata["avg_degree"] == 4.0
        assert gc_deg_suite.metadata["edge_prob"] is None
        assert gc_deg_suite.metadata["planted"] is True

        gc_suite_path = tmp_path / "gc_suite.json"
        rc, _, err = _run_mcb(
            capsys,
            "generate-suite",
            "graph_coloring",
            "--n-vars",
            "4",
            "--n-colors",
            "3",
            "--edge-prob",
            "0.5",
            "--n-instances",
            "2",
            "--suite-seed",
            "5",
            "--output",
            str(gc_suite_path),
        )
        assert rc == 0, err
        gc_suite = load_suite(gc_suite_path)
        assert gc_suite.problem_name == "graph_coloring"
        assert gc_suite.metadata["avg_degree"] is None
        assert gc_suite.metadata["edge_prob"] == 0.5
        assert gc_suite.metadata["planted"] is False

        rc, out, err = _run_mcb(
            capsys,
            "eval",
            "graph_coloring",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionColoringCompiler",
            "--n-vars",
            "4",
            "--n-colors",
            "3",
            "--n-instances",
            "2",
            "--dry-run",
        )
        assert rc == 0, err
        assert "Validated 2 instance(s)" in out

        gc_hard_rep = tmp_path / "gc_hard_report.json"
        rc, _, err = _run_mcb(
            capsys,
            "eval",
            "suite",
            "--problem",
            "graph_coloring",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionColoringCompiler",
            "--suite-file",
            str(gc_suite_path),
            "--decoder",
            "final_argmax",
            "--n-replicates",
            "3",
            "--T",
            "1.0",
            "--max-steps",
            "50",
            "--output",
            str(gc_hard_rep),
            "--quiet",
        )
        assert rc == 0, err
        gc_hard_dict = load_report_dict(gc_hard_rep)
        assert gc_hard_dict["problem_name"] == "graph_coloring"
        assert gc_hard_dict["decoder_name"] == "final_argmax"

        gc_soft_rep = tmp_path / "gc_soft_report.json"
        rc, _, err = _run_mcb(
            capsys,
            "eval",
            "graph_coloring",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionColoringCompiler",
            "--n-vars",
            "4",
            "--n-colors",
            "3",
            "--n-instances",
            "2",
            "--decoder",
            "final_categorical_ratio",
            "--discretizer",
            "categorical",
            "--n-decode-samples",
            "2",
            "--n-replicates",
            "3",
            "--T",
            "1.0",
            "--max-steps",
            "50",
            "--output",
            str(gc_soft_rep),
            "--quiet",
        )
        assert rc == 0, err
        gc_soft_dict = load_report_dict(gc_soft_rep)
        assert gc_soft_dict["decoder_name"] == "final_categorical_ratio+categorical"
        assert all(r["n_assignments"] == 6 for r in gc_soft_dict["instance_reports"])

        # Infer problem and default decoder from eval suite --suite-file
        gc_inferred_rep = tmp_path / "gc_inferred_report.json"
        rc, _, err = _run_mcb(
            capsys,
            "eval",
            "suite",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionColoringCompiler",
            "--suite-file",
            str(gc_suite_path),
            "--n-replicates",
            "3",
            "--T",
            "1.0",
            "--max-steps",
            "50",
            "--output",
            str(gc_inferred_rep),
            "--quiet",
        )
        assert rc == 0, err
        gc_inferred_dict = load_report_dict(gc_inferred_rep)
        assert gc_inferred_dict["problem_name"] == "graph_coloring"
        assert gc_inferred_dict["decoder_name"] == "final_argmax"

        # Categorical tie_policy works via CLI
        rc, _, err = _run_mcb(
            capsys,
            "eval",
            "suite",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionColoringCompiler",
            "--suite-file",
            str(gc_suite_path),
            "--decoder",
            "final_argmax",
            "--tie-policy",
            "invalid",
            "--n-replicates",
            "2",
            "--T",
            "1.0",
            "--max-steps",
            "50",
            "--quiet",
        )
        assert rc == 0, err

        # Explicit --problem mismatch against --suite-file fails
        rc_mismatch, _, err_mismatch = _run_mcb(
            capsys,
            "eval",
            "suite",
            "--problem",
            "3sat",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
            "--suite-file",
            str(gc_suite_path),
        )
        assert rc_mismatch != 0
        assert "does not match" in err_mismatch

        # --dry-run on eval suite reports inferred problem and decoder, and catches readout mismatches
        rc_dry_ok, out_dry_ok, err_dry_ok = _run_mcb(
            capsys,
            "eval",
            "suite",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionColoringCompiler",
            "--suite-file",
            str(gc_suite_path),
            "--dry-run",
        )
        assert rc_dry_ok == 0, err_dry_ok
        assert "'graph_coloring' suite" in out_dry_ok
        assert "decoder='final_argmax'" in out_dry_ok

        rc_dry_bin, _, err_dry_bin = _run_mcb(
            capsys,
            "eval",
            "graph_coloring",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionColoringCompiler",
            "--n-vars",
            "4",
            "--n-colors",
            "3",
            "--decoder",
            "final_majority",
            "--dry-run",
        )
        assert rc_dry_bin != 0
        assert "BinaryPairReadout" in err_dry_bin

        rc_dry_cat, _, err_dry_cat = _run_mcb(
            capsys,
            "eval",
            "3sat",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
            "--n-vars",
            "3",
            "--decoder",
            "final_argmax",
            "--dry-run",
        )
        assert rc_dry_cat != 0
        assert "CategoricalReadout" in err_dry_cat

    def test_cli_subgraph_iso_generate_eval_and_dry_run(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        si_suite_path = tmp_path / "subiso_suite.json"
        rc, _, err = _run_mcb(
            capsys,
            "generate-suite",
            "subgraph_iso",
            "--n-pattern",
            "3",
            "--n-target",
            "4",
            "--pattern-edge-prob",
            "0.5",
            "--target-edge-prob",
            "0.5",
            "--induced",
            "--planted",
            "--n-instances",
            "2",
            "--suite-seed",
            "5",
            "--output",
            str(si_suite_path),
        )
        assert rc == 0, err
        loaded = load_suite(si_suite_path)
        assert loaded.problem_name == "subgraph_iso"
        assert loaded.metadata["induced"] is True
        assert loaded.metadata["planted"] is True
        assert len(loaded.instances) == 2

        si_rep = tmp_path / "subiso_report.json"
        rc, _, err = _run_mcb(
            capsys,
            "eval",
            "suite",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSubgraphIsoCompiler",
            "--suite-file",
            str(si_suite_path),
            "--n-replicates",
            "3",
            "--T",
            "1.0",
            "--max-steps",
            "50",
            "--output",
            str(si_rep),
            "--quiet",
        )
        assert rc == 0, err
        si_dict = load_report_dict(si_rep)
        assert si_dict["problem_name"] == "subgraph_iso"
        assert si_dict["decoder_name"] == "final_argmax"

        rc_dry, out_dry, err_dry = _run_mcb(
            capsys,
            "eval",
            "subgraph_iso",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSubgraphIsoCompiler",
            "--n-pattern",
            "3",
            "--n-target",
            "4",
            "--n-instances",
            "1",
            "--dry-run",
        )
        assert rc_dry == 0, err_dry
        assert "'subgraph_iso' suite" in out_dry
        assert "decoder='final_argmax'" in out_dry

    def test_cli_hamiltonian_path_generate_eval_and_toggles(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        # Default Adleman setting
        hp_suite_path = tmp_path / "hp_suite.json"
        rc, _, err = _run_mcb(
            capsys,
            "generate-suite",
            "hamiltonian_path",
            "--n-vars",
            "4",
            "--planted",
            "--n-instances",
            "2",
            "--suite-seed",
            "3",
            "--output",
            str(hp_suite_path),
        )
        assert rc == 0, err
        loaded = load_suite(hp_suite_path)
        assert loaded.problem_name == "hamiltonian_path"
        assert loaded.metadata["directed"] is True
        assert loaded.metadata["cycle"] is False
        assert loaded.metadata["pin_endpoints"] is True
        assert loaded.metadata["planted"] is True

        # Undirected cycle toggle works cleanly without --no-pin-endpoints
        hp_cyc_path = tmp_path / "hp_cyc.json"
        rc, _, err = _run_mcb(
            capsys,
            "generate-suite",
            "hamiltonian_path",
            "--n-vars",
            "4",
            "--no-directed",
            "--cycle",
            "--n-instances",
            "1",
            "--output",
            str(hp_cyc_path),
        )
        assert rc == 0, err
        cyc_loaded = load_suite(hp_cyc_path)
        assert cyc_loaded.metadata["directed"] is False
        assert cyc_loaded.metadata["cycle"] is True
        assert cyc_loaded.metadata["pin_endpoints"] is False

        # Eval saved suite infers problem & final_argmax
        hp_rep = tmp_path / "hp_report.json"
        rc, _, err = _run_mcb(
            capsys,
            "eval",
            "suite",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionHamiltonianPathCompiler",
            "--suite-file",
            str(hp_suite_path),
            "--n-replicates",
            "3",
            "--T",
            "1.0",
            "--max-steps",
            "50",
            "--output",
            str(hp_rep),
            "--quiet",
        )
        assert rc == 0, err
        hp_dict = load_report_dict(hp_rep)
        assert hp_dict["problem_name"] == "hamiltonian_path"
        assert hp_dict["decoder_name"] == "final_argmax"

        # Dry run on inline hamiltonian_path target
        rc_dry, out_dry, err_dry = _run_mcb(
            capsys,
            "eval",
            "hamiltonian_path",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionHamiltonianPathCompiler",
            "--n-vars",
            "4",
            "--no-pin-endpoints",
            "--n-instances",
            "1",
            "--dry-run",
        )
        assert rc_dry == 0, err_dry
        assert "'hamiltonian_path' suite" in out_dry
        assert "decoder='final_argmax'" in out_dry

        # Reject incompatible --cycle --pin-endpoints combination
        rc_bad, _, err_bad = _run_mcb(
            capsys,
            "generate-suite",
            "hamiltonian_path",
            "--cycle",
            "--pin-endpoints",
            "--output",
            str(tmp_path / "bad_cyc.json"),
        )
        assert rc_bad != 0
        assert "pin_endpoints=True" in err_bad

    @pytest.mark.parametrize(
        "bad_argv",
        [
            ["validate", "3sat", "--submission", "x:y"],
            ["generate-suite", "3sat", "--weighted", "--output", "out.json"],
            [
                "eval",
                "maxcut",
                "--submission",
                "tests/fixtures_submissions.py:ToyMassActionDualRailCompiler",
                "--alpha",
                "2.0",
            ],
            [
                "eval",
                "suite",
                "--submission",
                "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
                "--suite-file",
                "s.json",
                "--alpha",
                "3.0",
            ],
            [
                "generate-suite",
                "3xorsat",
                "--n-colors",
                "3",
                "--output",
                "out.json",
            ],
            [
                "generate-suite",
                "3xorsat",
                "--unplanted",
                "--output",
                "out.json",
            ],
            [
                "generate-suite",
                "graph_coloring",
                "--unplanted",
                "--output",
                "out.json",
            ],
            [
                "generate-suite",
                "graph_coloring",
                "--avg-degree",
                "3.5",
                "--edge-prob",
                "0.5",
                "--output",
                "out.json",
            ],
            [
                "generate-suite",
                "subgraph_iso",
                "--n-vars",
                "4",
                "--output",
                "out.json",
            ],
            [
                "generate-suite",
                "hamiltonian_path",
                "--n-pattern",
                "4",
                "--output",
                "out.json",
            ],
        ],
    )
    def test_inapplicable_problem_flags_rejected_by_parser(
        self, capsys: pytest.CaptureFixture[str], bad_argv: list[str]
    ) -> None:
        with pytest.raises(SystemExit) as exc_info:
            _run_mcb(capsys, *bad_argv)
        assert exc_info.value.code == 2
