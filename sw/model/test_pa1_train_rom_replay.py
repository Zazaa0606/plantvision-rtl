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
import json
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pa1_train_rom_replay import (
    assert_safe_destination, create_tb, finalize_failed_replay,
    persist_status, sha256_selected_ids, sha256_selected_images,
    verify_input_drift,
)
from plantvision_data_gate import LeafSample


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


    def test_selection_digest_tracks_leaf_ids_without_order_dependence(self) -> None:
        """Same selected rows yield one digest; label/group changes change it."""
        a=LeafSample("color/A/one.jpg", "tomato__healthy", "A", "g1")
        b=LeafSample("color/B/two.jpg", "tomato__early_blight", "B", "g2")
        c=LeafSample("color/B/two.jpg", "tomato__early_blight", "B", "different")
        self.assertEqual(sha256_selected_ids([a,b]),sha256_selected_ids([b,a]))
        self.assertNotEqual(sha256_selected_ids([a,b]),sha256_selected_ids([a,c]))

    def test_train_image_content_digest_detects_mutation(self) -> None:
        """Fingerprint changes when TRAIN image bytes change at the same path."""
        with tempfile.TemporaryDirectory() as location:
            source=Path(location)/"color/A/one.jpg"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"synthetic-a")
            row=LeafSample("color/A/one.jpg","tomato__healthy","A","g1")
            old=sha256_selected_images(Path(location),[row])
            source.write_bytes(b"synthetic-b")
            self.assertNotEqual(old,sha256_selected_images(Path(location),[row]))

    def test_failed_replay_has_hashed_rom_and_explicit_failure(self) -> None:
        """An aborted run must not appear to be a successful replay."""
        with tempfile.TemporaryDirectory() as location:
            folder=Path(location)
            (folder/"conv1_w8.mem").write_text("7f\\n",encoding="ascii")
            info={"status":"IN_PROGRESS_PROVISIONAL_NOT_D2_ACCEPTANCE",
                  "gate_metadata_sha256":{"dataset_manifest":"hash"}}
            persist_status(folder,info)
            finalize_failed_replay(folder,info,RuntimeError("synthetic mismatch"),"RTL_REPLAY")
            saved=json.loads((folder/"provisional_replay_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(saved["status"].startswith("FAILED_"))
            self.assertEqual(saved["failure_stage"],"RTL_REPLAY")
            self.assertEqual(saved["error_type"],"RuntimeError")
            self.assertEqual(len(saved["rom_sha256"]["conv1_w8.mem"]),64)
            self.assertNotIn("synthetic mismatch",json.dumps(saved))

    def test_drift_check_rejects_metadata_and_selection_change(self) -> None:
        """Re-select and compare metadata and group sample fingerprints."""
        a=LeafSample("color/A/a.jpg","tomato__healthy","A","g1")
        b=LeafSample("color/B/b.jpg","tomato__early_blight","B","g2")
        m={"dataset_manifest":"original"}
        original={
            "seed":2026,"gate_metadata_sha256":m,
            "train_selection_sha256":sha256_selected_ids([a]),
            "internal_val_selection_sha256":sha256_selected_ids([b]),
            "train_image_content_sha256":"dummy",
        }
        with patch("pa1_train_rom_replay.select_safe_samples",
                   return_value=([a],[b],{"metadata_sha256":{"dataset_manifest":"changed"}})):
            with self.assertRaisesRegex(RuntimeError,"drift"):
                verify_input_drift(Path("."),[a],[b],original)
        with patch("pa1_train_rom_replay.select_safe_samples",
                   return_value=([b],[a],{"metadata_sha256":m})):
            with self.assertRaisesRegex(RuntimeError,"drift"):
                verify_input_drift(Path("."),[a],[b],original)


if __name__ == "__main__":
    unittest.main()