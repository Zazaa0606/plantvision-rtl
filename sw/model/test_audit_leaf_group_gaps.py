"""Synthetic-fixture regressions for read-only Tomato Healthy D0 image QA."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import csv
import tempfile
import unittest

from PIL import Image

from audit_leaf_group_gaps import (
    AuditedImage,
    audit_tomato_healthy,
    cross_split_fingerprints,
    difference_hash,
    gh_candidate_id,
    inspect_image,
)


def fixture_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    """Write a small synthetic source manifest, never an actual user dataset."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("dataset", "variant", "split", "raw_label", "relative_path", "filename"),
        )
        writer.writeheader()
        writer.writerows(rows)


class LeafGapAuditTests(unittest.TestCase):
    """Confirm conservative grouping, actual read-only decoding and QA comparisons."""

    def setUp(self) -> None:
        """Create source-shaped artificial PNGs in a disposable directory."""
        self.temp = tempfile.TemporaryDirectory(prefix="plantvision_gh_audit_")
        self.root = Path(self.temp.name)
        self.pv = self.root / "data" / "raw" / "plantvillage"
        self.label_root = self.pv / "color" / "Tomato___healthy"
        self.label_root.mkdir(parents=True)
        self.manifest = self.root / "data" / "metadata" / "dataset_manifest.csv"
        self.leafmap = self.pv / "leaf_grouping" / "leaf-map.json"
        self.leafmap.parent.mkdir(parents=True)
        self.leafmap.write_text(
            '{"rs_hl 0001":["Tomato___healthy:::7.0"]}', encoding="utf-8"
        )
        self.rows: list[dict[str, str]] = []

    def tearDown(self) -> None:
        """Remove only this test's synthetic fixture directory."""
        self.temp.cleanup()

    def add_source(
        self,
        split: str,
        name: str,
        color: tuple[int, int, int],
        copy_of: str | None = None,
    ) -> None:
        """Add one artificial image and its manifest record without real data."""
        path = self.label_root / name
        if copy_of:
            path.write_bytes((self.label_root / copy_of).read_bytes())
        else:
            Image.new("RGB", (12, 12), color=color).save(path, format="PNG")
        self.rows.append({
            "dataset": "PlantVillage",
            "variant": "color",
            "split": split,
            "raw_label": "Tomato___healthy",
            "relative_path": f"color/Tomato___healthy/{name}",
            "filename": name,
        })

    def make_fixture(self) -> None:
        """Create one cross-split exact pair plus unrelated/mapped images."""
        first = "uuid1___GH_HL Leaf 220.png"
        self.add_source("train", first, (255, 10, 100))
        self.add_source(
            "test", "uuid2___GH_HL Leaf 220.1.png", (0, 0, 0),
            copy_of=first,
        )
        self.add_source("train", "uuid3___RS_HL 0001.png", (20, 30, 40))
        self.add_source("train", "uuid4___GH_HL Leaf 221.png", (50, 60, 70))
        self.add_source("test", "uuid5___CG1.png", (0, 40, 100))
        self.add_source("test", "uuid6___GH_HL Leaf 222.1.png", (80, 90, 120))
        fixture_manifest(self.manifest, self.rows)

    def test_gh_numeric_id_is_candidate_only(self) -> None:
        """Recognize numbered GH variants but never accept malformed suffixes."""
        self.assertEqual(gh_candidate_id("abc___GH_HL Leaf 220.2.JPG"), "220")
        self.assertEqual(gh_candidate_id("abc___GH_HL Leaf 220.JPG"), "220")
        self.assertIsNone(gh_candidate_id("abc___GH_HL Leaf 220.1JPG.JPG"))
        self.assertIsNone(gh_candidate_id("abc___RS_HL 220.JPG"))

    def test_dhash_is_exactly_64_bit_and_deterministic(self) -> None:
        """Hash equal image pixels deterministically without reading filenames."""
        with Image.new("RGB", (12, 12), color=(3, 20, 100)) as image:
            first = difference_hash(image)
            second = difference_hash(image.copy())
        self.assertEqual(first, second)
        self.assertGreaterEqual(first, 0)
        self.assertLessEqual(first, (1 << 64) - 1)

    def test_exact_and_near_cross_split_pairs_are_disjoint(self) -> None:
        """Separate byte-exact, pixel-exact and dHash-only near candidates."""
        images = [
            AuditedImage("train", "a", None, "220", "same", "pixels", 0),
            AuditedImage("test", "b", None, "220", "same", "pixels", 0),
            AuditedImage("train", "c", None, "221", "diffA", "pixelsC", 0b10101),
            AuditedImage("test", "d", None, "222", "diffB", "pixelsD", 0b10100),
        ]
        result = cross_split_fingerprints(images, dhash_distance=1)
        self.assertEqual(result["byte_exact"]["cross_split_pairs"], 1)
        self.assertEqual(result["pixel_exact"]["cross_split_pairs"], 1)
        self.assertEqual(result["dhash_nonpixel_exact"]["cross_split_pairs"], 1)
        self.assertTrue(all(
            item["hamming"] <= 1 for item in result["dhash_nonpixel_exact"]["examples"]
        ))

    def test_cross_split_invalid_hamming_threshold_rejected(self) -> None:
        """Reject impossible values instead of hiding a threshold change."""
        for limit in (-1, 65):
            with self.assertRaises(ValueError):
                cross_split_fingerprints([], limit)
        with self.assertRaises(ValueError):
            cross_split_fingerprints([], 4, -1)

    def test_image_inspection_is_read_only_and_reproducible(self) -> None:
        """Confirm native pixel and byte hashes without modifying image files."""
        self.add_source("train", "uuid___GH_HL Leaf 8.png", (255, 2, 100))
        path = self.label_root / "uuid___GH_HL Leaf 8.png"
        original = path.read_bytes()
        one = inspect_image(path)
        two = inspect_image(path)
        self.assertEqual(one, two)
        self.assertEqual(one[0], sha256(original).hexdigest())
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(one[3], "RGB")

    def test_full_audit_detects_overlap_without_writing_data(self) -> None:
        """Report candidate GH overlap, exact duplicates and immutable inputs."""
        self.make_fixture()
        before = (
            self.manifest.read_bytes(),
            self.leafmap.read_bytes(),
            {
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in self.label_root.iterdir()
            },
        )
        result = audit_tomato_healthy(self.root)
        repeated = audit_tomato_healthy(self.root)
        self.assertEqual(result, repeated)
        self.assertEqual(result["images_fully_decoded"], {"train": 3, "test": 3})
        self.assertEqual(result["unmapped_leaf_records"], {"train": 2, "test": 3})
        self.assertEqual(result["gh_candidate"]["overlapping_numeric_identifiers"], 1)
        self.assertEqual(result["gh_candidate"]["overlap_affected_train_records"], 1)
        self.assertEqual(result["gh_candidate"]["overlap_affected_test_records"], 1)
        self.assertEqual(result["cross_split_integrity"]["byte_exact"]["cross_split_pairs"], 1)
        self.assertEqual(result["cross_split_integrity"]["pixel_exact"]["cross_split_pairs"], 1)
        self.assertEqual(result["test_use"], "READ_ONLY_DEDUPLICATION_QA_NOT_MODEL_EVALUATION")
        after = (
            self.manifest.read_bytes(),
            self.leafmap.read_bytes(),
            {
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in self.label_root.iterdir()
            },
        )
        self.assertEqual(before, after)

    def test_rejects_manifest_path_traversal(self) -> None:
        """Fail closed if metadata points outside the approved image directory."""
        self.make_fixture()
        bad = dict(self.rows[0])
        bad["relative_path"] = "color/Tomato___healthy/../../outside.png"
        fixture_manifest(self.manifest, [bad])
        with self.assertRaises(ValueError):
            audit_tomato_healthy(self.root)

    def test_rejects_wrong_source_label_directory(self) -> None:
        """Refuse to treat healthy data as if it originated in a disease folder."""
        self.make_fixture()
        bad = dict(self.rows[0])
        bad["relative_path"] = "color/Tomato___Early_blight/mismatch.png"
        fixture_manifest(self.manifest, [bad])
        with self.assertRaisesRegex(ValueError, "label and source folder"):
            audit_tomato_healthy(self.root)

    def test_unmatched_groups_remain_untrusted(self) -> None:
        """Do not export candidate GH names as accepted leaf-map groups."""
        self.make_fixture()
        report = audit_tomato_healthy(self.root)
        self.assertEqual(report["status"], "D0_AUDIT_EVIDENCE_NOT_APPROVED_LEAF_GROUPS")
        self.assertIn("uuid5___CG1.png", report["unmapped_unparseable_filename_examples"])
        self.assertEqual(report["source"], "PlantVillage COLOR Tomato___healthy")


if __name__ == "__main__":
    unittest.main()
