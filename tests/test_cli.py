"""CLI integration tests for ``mcb.cli.main`` and console script entrypoint."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mcb.cli import main as cli_main
from mcb.io.serialization import load_report_dict, load_sat3_suite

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
                "validate",
                "--submission",
                "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
                "--n-vars",
                "3",
                "--n-instances",
                "1",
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

    def test_generate_suite_roundtrip(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        suite_path = tmp_path / "cli_suite.json"
        rc, _, err = _run_mcb(
            capsys,
            "generate-suite",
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
        assert len(suite.instances) == 3
        assert all(inst.n_vars == 4 and inst.n_clauses == 8 for inst in suite.instances)

    def test_validate_pass_and_fail(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc_ok, out_ok, err_ok = _run_mcb(
            capsys,
            "validate",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
            "--n-vars",
            "3",
            "--n-instances",
            "2",
        )
        assert rc_ok == 0, err_ok
        assert "Validated 2 instance(s)" in out_ok

        rc_bad, _, err_bad = _run_mcb(
            capsys,
            "validate",
            "--submission",
            "tests/fixtures_submissions.py:InvalidNegativeX0SATCompiler",
            "--n-vars",
            "3",
            "--n-instances",
            "1",
        )
        assert rc_bad != 0
        assert "Error:" in err_bad

        rc_cap, _, err_cap = _run_mcb(
            capsys,
            "validate",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
            "--n-vars",
            "3",
            "--n-instances",
            "1",
            "--max-species",
            "2",
        )
        assert rc_cap != 0
        assert "max_species" in err_cap

    def test_eval_mass_action_hard_and_soft_sampler_with_suite_file(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        suite_path = tmp_path / "eval_suite.json"
        rc_gen, _, err_gen = _run_mcb(
            capsys,
            "generate-suite",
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
