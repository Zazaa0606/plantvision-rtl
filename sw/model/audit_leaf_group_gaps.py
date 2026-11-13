"""Read-only D0 image-integrity audit of PlantVillage Tomato Healthy splits.

This tool DOES NOT build or extend the training set. It examines the official
PlantVillage train/test files solely for leakage and filename-group QA.
Unknown leaf identifiers remain untrusted; candidate "GH_HL Leaf N" stems
must never be promoted to approved leaf groups without manual QA.

No source data, metadata, pixels, or model checkpoints are written anywhere.
Results are JSON aggregates plus a short list of candidate path pairs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from PIL import Image

from plantvision_data_gate import hash_file, leaf_group, read_csv, safe_relative_path


LABEL = "Tomato___healthy"
GH_LEAF = re.compile(r"^gh_hl leaf ([0-9]+)(?:\.([0-9]+))?$", re.IGNORECASE)


@dataclass(frozen=True)
class AuditedImage:
    """Immutable image fingerprint and conservative filename-group metadata."""

    split: str
    path: str
    group: str | None
    gh_candidate_id: str | None
    file_sha256: str
    decoded_sha256: str
    dhash64: int


def gh_candidate_id(filename: str) -> str | None:
    """Extract a *candidate* GH leaf number, not an approved leaf-group ID.

    The suffix .1, .2, etc. is interpreted as a possible second photograph;
    confirmation that the shared number means the same leaf is still required.
    """
    name = Path(filename).stem.rsplit("___", 1)[-1]
    match = GH_LEAF.fullmatch(name)
    return match.group(1) if match else None


def difference_hash(image: Image.Image) -> int:
    """Calculate a 64-bit grayscale difference hash for QA candidate discovery.

    dHash is not a proof of duplicate or same leaf. Similar backgrounds and
    healthy leaf textures can yield false-positive candidates.
    """
    preview = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(preview.tobytes())
    return sum(
        1 << (y * 8 + x)
        for y in range(8)
        for x in range(8)
        if pixels[y * 9 + x] > pixels[y * 9 + x + 1]
    )


def inspect_image(path: Path) -> tuple[str, str, int, str]:
    """Decode one image fully and return its byte, pixel and dHash fingerprints.

    The file is read only. Pixel SHA is computed from native-resolution RGB,
    not a resized training image. The original mode is returned for QA.
    """
    binary_sha = hash_file(path)
    with Image.open(path) as source:
        source.load()
        mode = source.mode
        rgb = source.convert("RGB")
        pixel_digest = sha256(
            f"{rgb.width}x{rgb.height}:".encode("ascii") + rgb.tobytes()
        ).hexdigest()
        perceptual = difference_hash(rgb)
    return binary_sha, pixel_digest, perceptual, mode


def cross_split_fingerprints(
    images: list[AuditedImage], dhash_distance: int = 4, max_examples: int = 8
) -> dict:
    """Find exact and candidate near matches exclusively across TRAIN vs TEST.

    Args:
        images: Successfully decoded image records for one source label.
        dhash_distance: Inclusive 64-bit Hamming threshold for candidates.
        max_examples: Maximum filenames shown in each evidence sample.

    Returns:
        Cross-split QA aggregate; a candidate is not an approved duplicate.

    Raises:
        ValueError: On invalid threshold or sample count.
    """
    if not 0 <= dhash_distance <= 64 or max_examples < 0:
        raise ValueError("Invalid candidate hash threshold or example limit")
    by_split = {split: [r for r in images if r.split == split] for split in ("train", "test")}
    train, test = by_split["train"], by_split["test"]
    exact_bytes = []
    exact_pixels = []
    near_nonexact = []
    for left in train:
        for right in test:
            if left.file_sha256 == right.file_sha256:
                exact_bytes.append((left, right))
            if left.decoded_sha256 == right.decoded_sha256:
                exact_pixels.append((left, right))
            if left.decoded_sha256 != right.decoded_sha256:
                distance = (left.dhash64 ^ right.dhash64).bit_count()
                if distance <= dhash_distance:
                    near_nonexact.append((distance, left, right))

    def pair_summary(pairs: list[tuple[AuditedImage, AuditedImage]]) -> dict:
        """Summarize affected image records without exporting images or weights."""
        return {
            "cross_split_pairs": len(pairs),
            "affected_train_images": len({x.path for x, _ in pairs}),
            "affected_test_images": len({y.path for _, y in pairs}),
            "examples": [
                {"train": a.path, "test": b.path} for a, b in pairs[:max_examples]
            ],
        }

    near_nonexact.sort(key=lambda x: (x[0], x[1].path, x[2].path))
    return {
        "byte_exact": pair_summary(exact_bytes),
        "pixel_exact": pair_summary(exact_pixels),
        "dhash_candidate_distance_max": dhash_distance,
        "dhash_nonpixel_exact": {
            "cross_split_pairs": len(near_nonexact),
            "affected_train_images": len({a.path for _, a, _ in near_nonexact}),
            "affected_test_images": len({b.path for _, _, b in near_nonexact}),
            "examples": [
                {"hamming": n, "train": a.path, "test": b.path}
                for n, a, b in near_nonexact[:max_examples]
            ],
        },
    }


def audit_tomato_healthy(research_root: Path, max_examples: int = 8) -> dict:
    """Audit all Healthy color images without training, calibrating or tuning.

    Results must not be used to select a CNN model based on official test images.
    The check does not prove scientific label correctness or resolve missing
    original leaf IDs; those decisions are assigned to data QA reviewers.

    Args:
        research_root: Existing Nông Lâm checkout, used strictly read-only.
        max_examples: Limit for evidence filenames in JSON.

    Returns:
        Deterministic aggregate report with input fingerprints.

    Raises:
        ValueError: If metadata refers outside the allowed color label folder.
        OSError: If a source image is missing, unreadable or cannot be decoded.
    """
    research_root = Path(research_root)
    pv_root = research_root / "data" / "raw" / "plantvillage"
    label_root = (pv_root / "color" / LABEL).resolve(strict=True)
    metadata = research_root / "data" / "metadata"
    manifest_path = metadata / "dataset_manifest.csv"
    map_path = pv_root / "leaf_grouping" / "leaf-map.json"
    manifest_hash = hash_file(manifest_path)
    map_hash = hash_file(map_path)
    leaf_map = json.loads(map_path.read_text(encoding="utf-8-sig"))

    count = Counter()
    missing = Counter()
    source_modes = Counter()
    gh_by_id: dict[str, Counter] = defaultdict(Counter)
    unclassified: list[str] = []
    images: list[AuditedImage] = []
    for row in read_csv(manifest_path):
        if (
            row.get("dataset") != "PlantVillage"
            or row.get("variant") != "color"
            or row.get("raw_label") != LABEL
            or row.get("split") not in ("train", "test")
        ):
            continue
        split = row["split"]
        count[split] += 1
        relative = safe_relative_path(row["relative_path"])
        if Path(relative).parts[1] != LABEL:
            raise ValueError("Manifest label and source folder differ")
        candidate = (pv_root / relative).resolve(strict=True)
        if label_root not in candidate.parents:
            raise ValueError("Source image path escapes PlantVillage COLOR")
        group = leaf_group(LABEL, row["filename"], leaf_map)
        guessed = gh_candidate_id(row["filename"]) if group is None else None
        if group is None:
            missing[split] += 1
            if guessed is None and len(unclassified) < max_examples:
                unclassified.append(row["filename"])
            if guessed is not None:
                gh_by_id[guessed][split] += 1
        byte_digest, pixel_digest, dhash, mode = inspect_image(candidate)
        source_modes[mode] += 1
        images.append(AuditedImage(
            split, relative, group, guessed, byte_digest, pixel_digest, dhash
        ))

    gh_overlap = {
        key: value for key, value in gh_by_id.items()
        if value["train"] and value["test"]
    }
    fingerprint = sha256()
    for item in sorted(images, key=lambda item: (item.split, item.path)):
        fingerprint.update(
            f"{item.split}\0{item.path}\0{item.file_sha256}\n".encode("utf-8")
        )
    return {
        "status": "D0_AUDIT_EVIDENCE_NOT_APPROVED_LEAF_GROUPS",
        "source": "PlantVillage COLOR Tomato___healthy",
        "test_use": "READ_ONLY_DEDUPLICATION_QA_NOT_MODEL_EVALUATION",
        "metadata_sha256": {"dataset_manifest": manifest_hash, "leaf_map": map_hash},
        "source_image_sha256_index": fingerprint.hexdigest(),
        "images_fully_decoded": dict(count),
        "original_image_modes": dict(source_modes),
        "unmapped_leaf_records": dict(missing),
        "gh_candidate": {
            "unique_numeric_identifiers": len(gh_by_id),
            "parseable_train_records": sum(c["train"] for c in gh_by_id.values()),
            "parseable_test_records": sum(c["test"] for c in gh_by_id.values()),
            "overlapping_numeric_identifiers": len(gh_overlap),
            "overlap_affected_train_records": sum(c["train"] for c in gh_overlap.values()),
            "overlap_affected_test_records": sum(c["test"] for c in gh_overlap.values()),
            "example_identifiers": sorted(gh_overlap, key=lambda z: (int(z), z))[:max_examples],
        },
        "unmapped_unparseable_filename_examples": unclassified,
        "cross_split_integrity": cross_split_fingerprints(images, max_examples=max_examples),
        "limitations": [
            "Shared GH numeric stems are only candidate leaf identities, not accepted original groups",
            "dHash near matches require visual review; resemblance is not proof of same leaf",
            "Filename and pixel hashes cannot establish class-label correctness",
            "Unmapped train/test records remain excluded from PlantVision training pilot",
            "PlantDoc TEST never opened; PlantVillage official TEST is QA-only",
        ],
    }


def main() -> int:
    """Print a read-only D0 QA report without writing results into source data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", required=True, type=Path)
    parser.add_argument("--examples", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(
        audit_tomato_healthy(args.research_root, args.examples),
        indent=2, ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
