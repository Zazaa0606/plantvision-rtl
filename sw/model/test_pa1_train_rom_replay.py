"""Pure-contract tests for the optional TRAIN-only PA1 ROM replay helper.

No private dataset is present in CI. These tests validate path isolation,
safety checks and the generated testbench's score/memory contract only.
The actual trained-ROM replay must run locally on Data Gate TRAIN inputs;
neither mode constitutes independent hardware acceptance.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pa1_train_rom_replay import assert_safe_destination, create_tb


class TrainRomReplayTests(unittest.TestCase):
    """Boundaries around private ROM export and deterministic score checking."""

    def test_reject_repo_and_research_tree_destinations(self) -> None:
        """Prohibit a source or Git tree write even before creating files."""
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            repo = root / "rtlrepo"
            research = root / "read_only_research"
            repo.mkdir()
            research.mkdir()
            for destination in (repo, repo / "data" / "rom", research,
                                research / "data" / "generated"):
                with self.subTest(destination=destination):
                    with self.assertRaises(ValueError):
                        assert_safe_destination(destination, repo, research)

    def test_refuse_overwriting_existing_output(self) -> None:
        """A repeat run must use a fresh output folder, never overwrite ROMs."""
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            repo = root / "repo"
            research = root / "research"
            output = root / "output"
            repo.mkdir()
            research.mkdir()
            output.mkdir()
            (output / "original.mem").write_text("ff\n", encoding="ascii")
            with self.assertRaises(FileExistsError):
                assert_safe_destination(output, repo, research)
            self.assertEqual((output / "original.mem").read_text(encoding="ascii"), "ff\n")

    def test_fresh_destination_is_accepted(self) -> None:
        """A new sibling directory outside both checkouts is a valid target."""
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            repo = root / "repo"
            research = root / "research"
            repo.mkdir()
            research.mkdir()
            assert_safe_destination(root / "fresh", repo, research)

    def test_generated_bench_uses_canonical_rom_filenames(self) -> None:
        """The replay checker must use named signed ROMs and expected scores."""
        with tempfile.TemporaryDirectory() as location:
            tb = create_tb(Path(location), (1318, -31), 0, 9206, 14487)
            text = tb.read_text(encoding="ascii")
            for value in ("conv1_w8.mem", "conv1_b32.mem",
                          "conv2_w8.mem", "conv2_b32.mem",
                          "fc_w8.mem", "fc_b32.mem",
                          "train_sample_chw8.mem"):
                with self.subTest(rom=value):
                    self.assertIn(f'"{value}"', text)
            self.assertIn("32'sh00000526", text)  # 1318
            self.assertIn("32'shffffffe1", text)  # -31
            self.assertIn("32'h000023f6", text)  # 9206
            self.assertIn("32'h00003897", text)  # 14487
            self.assertNotIn("__SCORE", text)


if __name__ == "__main__":
    unittest.main()