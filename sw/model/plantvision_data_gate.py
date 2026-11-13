"""Read-only, leaf-group-safe PlantVillage training/validation selection.

The PlantVision pilot uses only PlantVillage COLOR rows whose official split is
TRAIN. PlantDoc TEST is never opened, parsed or used for model selection. The
reference PlantVillage TEST split is inspected at metadata level solely to
exclude overlapping leaf groups from training.

Unreviewed or missing leaf-group metadata is conservatively excluded, as are
all known cross-split TRAIN exclusion candidates regardless of approval state.
No source dataset or research metadata is written or modified.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


CLASS_SETS = {
    "tomato2": ("tomato__healthy", "tomato__early_blight"),
    "tomato4": (
        "tomato__healthy",
        "tomato__early_blight",
        "tomato__late_blight",
        "tomato__bacterial_spot",
    ),
}


@dataclass(frozen=True)
class LeafSample:
    """One original PlantVillage COLOR image selected for a particular split.

    Attributes:
        relative_path: Sanitized path relative to data/raw/plantvillage.
        canonical_class: Stable semantic label in the Nông Lâm class mapping.
        raw_label: Exact PlantVillage source folder label.
        group_id: Original leaf-group identifier, scoped to its raw label.
    """

    relative_path: str
    canonical_class: str
    raw_label: str
    group_id: str


def hash_file(path: Path) -> str:
    """Fingerprint a metadata file without changing it or reading any test images."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read metadata without altering the source file or index."""
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def safe_relative_path(value: str) -> str:
    """Validate a dataset-relative POSIX path before accessing image files.

    Rejects absolute paths, Windows drive prefixes, traversal, empty path
    segments and paths not beneath the authorized PlantVillage COLOR tree.

    Raises:
        ValueError: When the source row points outside the approved tree.
    """
    if not value or "\\" in value or ":" in value:
        raise ValueError(f"Unsafe dataset-relative image path: {value!r}")
    segments = value.split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        raise ValueError(f"Noncanonical dataset-relative image path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value:
        raise ValueError(f"Unsafe dataset-relative image path: {value!r}")
    if path.parts[0] != "color" or len(path.parts) < 3:
        raise ValueError(f"Expected PlantVillage COLOR image path, got {value!r}")
    return path.as_posix()


def leaf_group(raw_label: str, filename: str, leaf_map: dict) -> str | None:
    """Find the sole leaf-map group assigned to this precise source label.

    The map can include several different crop labels for one filename key.
    Matching only the exact raw label avoids incorrectly joining distinct
    PlantVillage classes that reuse a filename stem.
    """
    key = Path(filename).stem.rsplit("___", 1)[-1].casefold()
    matching = [
        tag for tag in leaf_map.get(key, [])
        if isinstance(tag, str) and tag.startswith(raw_label + ":::")
    ]
    return matching[0] if len(matching) == 1 else None


def select_safe_samples(
    research_root: Path,
    class_set: str = "tomato2",
    seed: int = 2026,
    validation_fraction: float = 0.2,
) -> tuple[list[LeafSample], list[LeafSample], dict]:
    """Select group-disjoint TRAIN and validation images from a read-only study.

    Args:
        research_root: Directory of the Nông Lâm research checkout.
        class_set: Either tomato2 (baseline) or tomato4 (candidate extension).
        seed: Reproducible group-level shuffle seed.
        validation_fraction: Proportion of leaf groups reserved from PV TRAIN.

    Returns:
        (training samples, validation samples, metadata-only QA report).

    Raises:
        ValueError: When mapping is not MATCH, a class lacks enough safe groups,
            or input arguments are inconsistent.
        FileNotFoundError: When required metadata or leaf grouping is unavailable.

    Neither split contains PlantVillage official TEST or any PlantDoc images.
    """
    if class_set not in CLASS_SETS:
        raise ValueError(f"Unknown class set: {class_set!r}")
    if not 0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    research_root = Path(research_root)
    metadata = research_root / "data" / "metadata"
    pv_root = research_root / "data" / "raw" / "plantvillage"
    leaf_map = json.loads(
        (pv_root / "leaf_grouping" / "leaf-map.json").read_text(encoding="utf-8-sig")
    )
    selected_classes = CLASS_SETS[class_set]
    mapping_rows = read_csv(metadata / "shared_classes.csv")
    mapping = {
        row["canonical_class"]: row
        for row in mapping_rows if row.get("canonical_class") in selected_classes
    }
    if set(mapping) != set(selected_classes):
        raise ValueError("Requested class missing from shared_classes.csv")
    for canonical in selected_classes:
        if mapping[canonical]["status"] != "MATCH":
            raise ValueError(f"Class not approved at mapping level: {canonical}")

    label_to_canonical = {
        mapping[name]["plantvillage_label"]: name for name in selected_classes
    }
    if len(label_to_canonical) != len(selected_classes):
        raise ValueError("Multiple canonical classes use the same source label")

    metadata_provenance = {
        name: hash_file(path)
        for name, path in (
            ("dataset_manifest", metadata / "dataset_manifest.csv"),
            ("shared_classes", metadata / "shared_classes.csv"),
            ("exclusion_candidates", metadata / "train_side_exclusion_review_manifest.csv"),
            ("leaf_group_map", pv_root / "leaf_grouping" / "leaf-map.json"),
        )
    }
    provisional_exclusions = {
        row["train_relative_path"]
        for row in read_csv(metadata / "train_side_exclusion_review_manifest.csv")
        if row["dataset"] == "PlantVillage"
    }
    manifest = read_csv(metadata / "dataset_manifest.csv")
    selected_train: dict[str, list[LeafSample]] = defaultdict(list)
    official_test_groups: dict[str, set[str]] = defaultdict(set)
    counters: dict[str, Counter] = {name: Counter() for name in selected_classes}

    for row in manifest:
        if row.get("dataset") != "PlantVillage" or row.get("variant") != "color":
            continue
        raw_label = row.get("raw_label", "")
        if raw_label not in label_to_canonical or row.get("split") not in {"train", "test"}:
            continue
        canonical = label_to_canonical[raw_label]
        stats = counters[canonical]
        split = row["split"]
        stats[f"source_{split}"] += 1
        group_id = leaf_group(raw_label, row["filename"], leaf_map)
        if group_id is None:
            stats[f"unmapped_{split}"] += 1
            continue
        if split == "test":
            official_test_groups[canonical].add(group_id)
            continue
        relative_path = safe_relative_path(row["relative_path"])
        if PurePosixPath(relative_path).parts[1] != raw_label:
            stats["label_directory_mismatch"] += 1
            continue
        if relative_path in provisional_exclusions:
            stats["provisional_train_exclusion"] += 1
            continue
        if row.get("read_status") != "ok":
            stats["header_not_ok"] += 1
            continue
        candidate_path = pv_root / relative_path
        if not candidate_path.is_file():
            stats["missing_image"] += 1
            continue
        if (pv_root / "color").resolve() not in candidate_path.resolve().parents:
            stats["unsafe_symlink_path"] += 1
            continue
        selected_train[canonical].append(
            LeafSample(relative_path, canonical, raw_label, group_id)
        )

    training: list[LeafSample] = []
    validation: list[LeafSample] = []
    for canonical in selected_classes:
        stats = counters[canonical]
        candidates = selected_train[canonical]
        safe = [
            sample for sample in candidates
            if sample.group_id not in official_test_groups[canonical]
        ]
        stats["train_overlaps_official_test"] = len(candidates) - len(safe)
        grouped: dict[str, list[LeafSample]] = defaultdict(list)
        for sample in safe:
            grouped[sample.group_id].append(sample)
        groups = sorted(grouped)
        if len(groups) < 2:
            raise ValueError(f"Too few independently grouped training leaves: {canonical}")
        random.Random(f"{seed}:{canonical}").shuffle(groups)
        n_validation = max(1, min(len(groups) - 1, round(len(groups) * validation_fraction)))
        validation_groups = set(groups[:n_validation])
        for group_id, samples in grouped.items():
            (validation if group_id in validation_groups else training).extend(samples)
        stats["safe_train_images"] = sum(
            len(grouped[group_id]) for group_id in grouped if group_id not in validation_groups
        )
        stats["safe_validation_images"] = sum(len(grouped[group_id]) for group_id in validation_groups)
        stats["safe_train_leaf_groups"] = len(groups) - len(validation_groups)
        stats["safe_validation_leaf_groups"] = len(validation_groups)
        stats["official_test_leaf_groups_checked_for_overlap"] = len(official_test_groups[canonical])

    assert {s.group_id for s in training}.isdisjoint({s.group_id for s in validation})
    report = {
        "metadata_sha256": metadata_provenance,
        "train_leaf_groups_sha256": hashlib.sha256(
            "\n".join(sorted({s.group_id for s in training})).encode("utf-8")
        ).hexdigest(),
        "validation_leaf_groups_sha256": hashlib.sha256(
            "\n".join(sorted({s.group_id for s in validation})).encode("utf-8")
        ).hexdigest(),
        "status": "PILOT_CANDIDATE_ONLY_D0_NOT_FROZEN",
        "source": "PlantVillage COLOR official TRAIN; local metadata read-only",
        "class_set": class_set,
        "classes": list(selected_classes),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "by_class": {name: dict(counters[name]) for name in selected_classes},
        "plantdoc_test_used": False,
        "final_mapping_approval": "PENDING_LEADER_AND_QA",
        "limitations": [
            "Leaf-group unmapped/ambiguous rows excluded, never auto-grouped",
            "Known train/test exact-match candidates excluded provisionally without modifying raw data",
            "Original PlantVillage TEST metadata read for overlap protection, not for training/evaluation",
            "No PlantDoc images opened; TEST remains sealed",
            "Image headers in original manifest are not full-image decode verification",
        ],
    }
    return training, validation, report


def main() -> int:
    """Run a metadata-only D0 pilot eligibility audit and print JSON to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--class-set", choices=CLASS_SETS, default="tomato2")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    _, _, report = select_safe_samples(args.research_root, args.class_set, args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
