"""CLI integration tests invoked via ``uv run mcb ...`` subprocesses."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from mcb.io.serialization import load_report_dict, load_sat3_suite

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_mcb(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    return subprocess.run(
        ["uv", "run", "mcb", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestCLIIntegration:
    """End-to-end subprocess tests for all mcb CLI subcommands."""

    def test_list_decoders(self) -> None:
        proc = _run_mcb("list-decoders")
        assert proc.returncode == 0, proc.stderr
        assert "final_majority" in proc.stdout
        assert "final_ratio" in proc.stdout
        assert "tail_mean_ratio" in proc.stdout

    def test_generate_suite_roundtrip(self, tmp_path: Path) -> None:
        suite_path = tmp_path / "cli_suite.json"
        proc = _run_mcb(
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
        assert proc.returncode == 0, proc.stderr
        assert suite_path.is_file()

        suite = load_sat3_suite(suite_path)
        assert suite.name == "cli_test_suite"
        assert suite.problem_name == "3sat"
        assert len(suite.instances) == 3
        assert all(inst.n_vars == 4 and inst.n_clauses == 8 for inst in suite.instances)

    def test_validate_pass_and_fail(self) -> None:
        proc_ok = _run_mcb(
            "validate",
            "--submission",
            "tests/fixtures_submissions.py:ToyMassActionSATCompiler",
            "--n-vars",
            "3",
            "--n-instances",
            "2",
        )
        assert proc_ok.returncode == 0, proc_ok.stderr
        assert "Validated 2 instance(s)" in proc_ok.stdout

        proc_bad_x0 = _run_mcb(
            "validate",
            "--submission",
            "tests/fixtures_submissions.py:InvalidNegativeX0SATCompiler",
            "--n-vars",
            "3",
            "--n-instances",
            "1",
        )
        assert proc_bad_x0.returncode != 0
        assert "Error:" in proc_bad_x0.stderr

        proc_cap_fail = _run_mcb(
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
        assert proc_cap_fail.returncode != 0
        assert "max_species" in proc_cap_fail.stderr

    def test_eval_mass_action_hard_and_soft_sampler_with_suite_file(
        self, tmp_path: Path
    ) -> None:
        suite_path = tmp_path / "eval_suite.json"
        gen = _run_mcb(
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
        assert gen.returncode == 0, gen.stderr

        # Hard decoder
        report_hard_path = tmp_path / "report_hard.json"
        eval_hard = _run_mcb(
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
        assert eval_hard.returncode == 0, eval_hard.stderr
        assert "Submission:" in eval_hard.stdout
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
        eval_soft = _run_mcb(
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
        assert eval_soft.returncode == 0, eval_soft.stderr
        soft_dict = load_report_dict(report_soft_path)
        assert soft_dict["decoder_name"] == "tail_mean_ratio+sample"
        assert all(r["n_assignments"] == 6 for r in soft_dict["instance_reports"])
        assert all(
            r["sim_stats"]["mean_steps"] is not None
            for r in soft_dict["instance_reports"]
        )

    def test_eval_custom_kinetics_and_hard_discretizer_error(
        self, tmp_path: Path
    ) -> None:
        report_path = tmp_path / "report_custom.json"
        proc = _run_mcb(
            "eval",
            "--submission",
            "tests/fixtures_submissions.py:ToyCustomKineticsSATCompiler",
            "--n-vars",
            "3",
            "--alpha",
            "2.0",
            "--n-instances",
            "2",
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
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout == ""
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
        proc_err = _run_mcb(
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
        assert proc_err.returncode != 0
        assert "Cannot combine a discretizer" in proc_err.stderr
