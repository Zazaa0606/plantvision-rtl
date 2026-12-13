"""Positive and negative regression tests for repository policy enforcement."""

import subprocess
import unittest
from unittest.mock import patch

import check_repo


class RepositoryPolicyTests(unittest.TestCase):
    """Verify tracked-file artifact protection without rejecting durable docs."""

    def assert_allowed(self, paths: list[str]) -> None:
        """Confirm every representative approved path passes the path policy."""
        errors: list[str] = []
        check_repo.validate_paths(paths, errors)
        self.assertEqual(errors, [], errors)

    def assert_rejected(self, paths: list[str]) -> None:
        """Confirm every blocked path fails individually, not just as a group."""
        for path in paths:
            with self.subTest(path=path):
                errors: list[str] = []
                check_repo.validate_paths([path], errors)
                self.assertTrue(errors, f"Expected a policy rejection for {path}")

    def test_allowed_durable_documents(self) -> None:
        """Do not block approved project reports merely because of basename."""
        self.assert_allowed([
            "README.md",
            "LICENSE.md",
            "doc/reports/summary.md",
            "doc/spec/PlantVision_RTL_SPEC_v0.3.md",
            "doc/reports/ppa_results.csv",
            ".github/PULL_REQUEST_TEMPLATE.md",
            ".github/ISSUE_TEMPLATE/bug_report.md",
            "sim/.gitkeep",
            "tb/PA1_INDEPENDENT_TEST.md",
        ])

    def test_allowed_design_assets_and_fixtures(self) -> None:
        """Permit scoped figures, report graphics and explicitly reviewed fixtures."""
        self.assert_allowed([
            "doc/figures/system_diagram.png",
            "synth/reports/ppa_area.png",
            "data/fixtures/synthetic_leaf.png",
            "sw/model/reference_model.py",
            "rtl/common/vga_timing.sv",
        ])

    def test_reject_generated_frame_data_and_model_checkpoints(self) -> None:
        """Reproduce Guardian's documented artifact false negatives."""
        self.assert_rejected([
            "sim/frame.ppm",
            "sim/screenshot.png",
            "assets/weights.ckpt",
            "data/raw/leaf.jpg",
            "data/processed/split.npy",
            "artifacts/model.tar.gz",
            "obj_dir/Vtop.cpp",
            "sim/trace.vcd",
            "exports/model.onnx",
            "secrets/private.pem",
            "frames/sample.jpeg",
            "exports/conv1_w8.mem",
            "exports/weights.hex",
        ])

    def test_reject_unscoped_markdown(self) -> None:
        """Block unscoped notes without rejecting a legitimate report summary."""
        self.assert_rejected([
            "notes.md",
            "sw/model/summary.md",
            "doc/tmp.md",
            "doc/scratch.md",
            ".github/workflows/notes.md",
        ])

    def test_reject_windows_separators_for_generated_files(self) -> None:
        """Reject Windows-path variants of blocked artifacts."""
        self.assert_rejected([
            "sim\\screenshot.png",
            "assets\\weights.ckpt",
        ])

    def test_reject_unsafe_paths(self) -> None:
        """Reject absolute and traversal paths, including Windows drives."""
        self.assert_rejected(["../secret.py", "/outside.py", "C:/secret.py"])

    def test_missing_git_must_fail_closed(self) -> None:
        """Never scan untracked local build outputs when Git is unavailable."""
        with patch.object(check_repo.subprocess, "run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, "Git checkout required"):
                check_repo.get_project_files()

    def test_wrong_checkout_root_must_fail_closed(self) -> None:
        """Prevent accidentally evaluating an unrelated enclosing Git project."""
        fake = subprocess.CompletedProcess(
            args=["git", "rev-parse"], returncode=0, stdout="/unrelated/project\n"
        )
        with patch.object(check_repo.subprocess, "run", return_value=fake):
            with self.assertRaisesRegex(RuntimeError, "Expected Git checkout"):
                check_repo.get_project_files()


if __name__ == "__main__":
    unittest.main()
