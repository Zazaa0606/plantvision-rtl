"""Regression tests for read-only leaf-group-safe PlantVillage selection."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from plantvision_data_gate import leaf_group, safe_relative_path, select_safe_samples


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write tiny synthetic metadata fixtures inside the test's temporary root."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class DataGateTests(unittest.TestCase):
    """Exercise group isolation, conservative exclusions and source integrity."""

    def setUp(self) -> None:
        """Create a minimal synthetic repo-shaped research tree for each test."""
        self.temp = tempfile.TemporaryDirectory(prefix="plantvision_d0_test_")
        self.root = Path(self.temp.name)
        self.metadata = self.root / "data" / "metadata"
        self.pvroot = self.root / "data" / "raw" / "plantvillage"
        self.labels = [
            ("tomato__healthy", "Tomato___healthy", "healthy"),
            ("tomato__early_blight", "Tomato___Early_blight", "early"),
        ]
        self.leaf_map = {}
        self.manifest = []
        self.paths = {}
        for canonical, raw_label, short_name in self.labels:
            for number in range(6):
                key = f"{short_name}_{number}"
                self.leaf_map[key] = [f"{raw_label}:::{number}.0"]
                for image_index in range(2):
                    relative = f"color/{raw_label}/000{image_index}___{key}.JPG"
                    image = self.pvroot / relative
                    image.parent.mkdir(parents=True, exist_ok=True)
                    image.write_bytes(b"synthetic-test-not-a-real-leaf-image")
                    split = "test" if number == 5 else "train"
                    self.manifest.append({
                        "dataset": "PlantVillage",
                        "variant": "color",
                        "split": split,
                        "raw_label": raw_label,
                        "filename": image.name,
                        "relative_path": relative,
                        "read_status": "ok",
                    })
                    self.paths[(canonical, number, image_index)] = relative
            # A safe group key can appear in both official train and test.
            overlap = self.paths[(canonical, 4, 0)]
            self.manifest.append({
                "dataset": "PlantVillage", "variant": "color",
                "split": "test", "raw_label": raw_label,
                "filename": Path(overlap).name, "relative_path": overlap,
                "read_status": "ok",
            })
        mapping_rows = [{
            "canonical_class": canonical,
            "plantvillage_label": raw,
            "status": "MATCH",
        } for canonical, raw, _ in self.labels]
        write_csv(
            self.metadata / "shared_classes.csv",
            ["canonical_class", "plantvillage_label", "status"], mapping_rows,
        )
        write_csv(
            self.metadata / "dataset_manifest.csv",
            ["dataset", "variant", "split", "raw_label", "filename", "relative_path", "read_status"],
            self.manifest,
        )
        write_csv(
            self.metadata / "train_side_exclusion_review_manifest.csv",
            ["dataset", "train_relative_path", "approval_status"],
            [{
                "dataset": "PlantVillage",
                "train_relative_path": self.paths[("tomato__healthy", 3, 0)],
                "approval_status": "PENDING_LEADER_QA",
            }],
        )
        path = self.pvroot / "leaf_grouping" / "leaf-map.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.leaf_map), encoding="utf-8")

    def tearDown(self) -> None:
        """Clean all synthetic fixture files outside the research checkout."""
        self.temp.cleanup()

    def test_deterministic_and_group_exclusive(self) -> None:
        """Validate repeatability and zero overlap between train and val groups."""
        train, val, report = select_safe_samples(self.root)
        train2, val2, _ = select_safe_samples(self.root)
        self.assertEqual(train, train2)
        self.assertEqual(val, val2)
        self.assertTrue(train and val)
        self.assertFalse({x.group_id for x in train} & {x.group_id for x in val})
        self.assertFalse(report["plantdoc_test_used"])

    def test_provisional_exclusions_and_protected_test_groups(self) -> None:
        """Exclude proposed exact-duplicate rows and groups seen in PV official test."""
        train, val, report = select_safe_samples(self.root)
        samples = train + val
        self.assertNotIn(self.paths[("tomato__healthy", 3, 0)], {s.relative_path for s in samples})
        self.assertNotIn("Tomato___healthy:::4.0", {s.group_id for s in samples})
        self.assertNotIn("Tomato___Early_blight:::4.0", {s.group_id for s in samples})
        self.assertGreater(report["by_class"]["tomato__healthy"]["train_overlaps_official_test"], 0)

    def test_source_manifest_is_not_modified(self) -> None:
        """Verify metadata remains byte-identical after selection."""
        path = self.metadata / "dataset_manifest.csv"
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        select_safe_samples(self.root)
        self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_manifest_fingerprints_are_reproducible(self) -> None:
        """Record exact metadata and leaf-group identities without copying raw images."""
        _, _, report = select_safe_samples(self.root)
        _, _, repeated = select_safe_samples(self.root)
        self.assertEqual(report["metadata_sha256"], repeated["metadata_sha256"])
        self.assertEqual(report["train_leaf_groups_sha256"], repeated["train_leaf_groups_sha256"])
        self.assertEqual(report["validation_leaf_groups_sha256"], repeated["validation_leaf_groups_sha256"])
        for key, filename in (
            ("dataset_manifest", self.metadata / "dataset_manifest.csv"),
            ("shared_classes", self.metadata / "shared_classes.csv"),
            ("exclusion_candidates", self.metadata / "train_side_exclusion_review_manifest.csv"),
            ("leaf_group_map", self.pvroot / "leaf_grouping" / "leaf-map.json"),
        ):
            self.assertEqual(report["metadata_sha256"][key], hashlib.sha256(filename.read_bytes()).hexdigest())

    def test_label_folder_mismatch_is_excluded(self) -> None:
        """Do not treat a healthy metadata row pointing into diseased folder as valid."""
        path = self.metadata / "dataset_manifest.csv"
        rows = self.manifest.copy()
        for row in rows:
            if row["raw_label"] == "Tomato___healthy" and row["split"] == "train":
                row["relative_path"] = "color/Tomato___Early_blight/incorrect.JPG"
                break
        write_csv(path, list(rows[0].keys()), rows)
        train, val, report = select_safe_samples(self.root)
        self.assertEqual(report["by_class"]["tomato__healthy"]["label_directory_mismatch"], 1)
        self.assertNotIn("color/Tomato___Early_blight/incorrect.JPG", {r.relative_path for r in train + val})

    def test_review_mapping_is_rejected(self) -> None:
        """Never silently promote REVIEW to a training-class approval."""
        path = self.metadata / "shared_classes.csv"
        content = path.read_text(encoding="utf-8")
        path.write_text(content.replace("MATCH", "REVIEW", 1), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not approved"):
            select_safe_samples(self.root)

    def test_unknown_class_set_is_rejected(self) -> None:
        """Require the explicit source-label scope declared by the pilot."""
        with self.assertRaisesRegex(ValueError, "Unknown class set"):
            select_safe_samples(self.root, class_set="all_38")

    def test_path_traversal_is_rejected(self) -> None:
        """Do not permit metadata-relative traversal outside the PV color tree."""
        for path in ("../escape.jpg", "/tmp/escape.jpg", "color/../escape.jpg", "test/leaf.jpg", "C:/secret"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    safe_relative_path(path)

    def test_noncanonical_paths_are_rejected(self) -> None:
        """Reject empty segments, dot components and trailing separators."""
        invalid = (
            "color/Tomato___healthy//leaf.JPG",
            "color/./Tomato___healthy/leaf.JPG",
            "color/Tomato___healthy/./leaf.JPG",
            "color/Tomato___healthy/",
            "color/Tomato___healthy/../leaf.JPG",
        )
        for path in invalid:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    safe_relative_path(path)

    def test_unmapped_and_ambiguous_groups_are_not_assumed(self) -> None:
        """Conservatively reject absent or multiply-assigned group identifiers."""
        self.assertIsNone(leaf_group("Tomato___healthy", "abc___unknown.JPG", self.leaf_map))
        bad = dict(self.leaf_map)
        bad["healthy_0"] = ["Tomato___healthy:::0.0", "Tomato___healthy:::9.0"]
        self.assertIsNone(leaf_group("Tomato___healthy", "abc___healthy_0.JPG", bad))


if __name__ == "__main__":
    unittest.main()
