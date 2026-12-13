"""Validate PlantVision repository layout, tracked artifacts and code documentation.

This intentionally does not validate CNN/VGA RTL functionality, synthesis or PPA.
Only Git-tracked files are checked; untracked local outputs are not reviewed.
"""

from __future__ import annotations

import ast
from pathlib import Path, PurePosixPath
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = (
    "README.md", "AGENTS.md", "CONTRIBUTING.md", "Makefile",
    "doc/spec/PlantVision_RTL_SPEC_v0.3.md",
    ".github/workflows/repo-check.yml",
    "rtl/common/.gitkeep", "rtl/pa1/.gitkeep", "rtl/pa2/.gitkeep",
    "tb/.gitkeep", "sim/.gitkeep", "synth/reports/.gitkeep",
    "sw/harness/.gitkeep", "sw/model/.gitkeep", "data/.gitkeep",
)
ROOT_MARKDOWN = frozenset({
    "README.md", "AGENTS.md", "CONTRIBUTING.md",
    "LICENSE.md", "CODE_OF_CONDUCT.md", "SECURITY.md",
})
TEMPORARY_DOC_NAMES = frozenset({
    "notes.md", "todo.md", "todos.md", "scratch.md",
    "temp.md", "tmp.md", "draft.md",
})
GENERATED_PREFIXES = (
    "data/raw/", "data/processed/", "weights/", "models/",
    "checkpoints/", "sim/", "obj_dir/", "build/", ".venv/",
)
FORBIDDEN_SUFFIXES = (
    ".zip", ".7z", ".tar", ".tar.gz",
    ".ckpt", ".pt", ".pth", ".onnx", ".h5", ".hdf5", ".npy", ".npz",
    ".vcd", ".fst", ".ppm", ".pem", ".key", ".mp4", ".mem", ".hex",
)
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")
APPROVED_IMAGE_LOCATIONS = (
    "doc/figures/", "doc/reports/", "synth/reports/", "data/fixtures/",
)


def get_project_files() -> list[str]:
    """List tracked files, rejecting repositories without a working Git checkout.

    Raises:
        RuntimeError: If Git is missing, the checkout is invalid, or its root
            differs from the PlantVision project root. Never scan untracked
            files as a fallback because local build products create false alarms.
    """
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise RuntimeError(f"Expected Git checkout at {ROOT}, found {top}")
        result = subprocess.run(
            ["git", "ls-files", "--cached", "-z"],
            cwd=ROOT, check=True, capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Git checkout required for tracked-file policy") from exc
    return sorted(name.decode("utf-8") for name in result.stdout.split(b"\0") if name)


def validate_scaffold(errors: list[str]) -> None:
    """Check the required lecturer layout and version markers in the live spec."""
    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            errors.append(f"Missing required scaffold file: {relative}")
    spec_path = ROOT / "doc/spec/PlantVision_RTL_SPEC_v0.3.md"
    if spec_path.is_file():
        spec = spec_path.read_text(encoding="utf-8").lower()
        if not all(term in spec for term in ("v0.3", "vga", "ppa")):
            errors.append("Specification v0.3 missing version/VGA/PPA markers")


def validate_paths(paths: list[str], errors: list[str]) -> None:
    """Reject tracked generated data while allowing legitimate durable documentation.

    Path-based checks cannot determine whether a report was approved or an
    image is properly licensed; that remains a human PR-review responsibility.
    """
    for raw_path in paths:
        relative = raw_path.replace("\\", "/")
        path = PurePosixPath(relative)
        lower = relative.casefold()
        if path.is_absolute() or ".." in path.parts or (path.parts and ":" in path.parts[0]):
            errors.append(f"Unsafe tracked path: {relative}")
            continue
        if relative == "sim/.gitkeep":
            continue
        if lower.startswith(GENERATED_PREFIXES):
            errors.append(f"Generated/private directory must not be tracked: {relative}")
        if lower.endswith(FORBIDDEN_SUFFIXES):
            errors.append(f"Generated/checkpoint/secret artifact must not be tracked: {relative}")
        if lower.endswith(IMAGE_SUFFIXES) and not lower.startswith(APPROVED_IMAGE_LOCATIONS):
            errors.append(f"Unreviewed image artifact outside designated fixtures/reports: {relative}")
        if path.suffix.casefold() != ".md":
            continue
        if len(path.parts) == 1 and path.name not in ROOT_MARKDOWN:
            errors.append(f"Unapproved top-level Markdown: {relative}")
        if len(path.parts) > 1 and path.parts[0] not in {"doc", ".github"} and relative != "tb/PA1_INDEPENDENT_TEST.md":
            errors.append(f"Markdown belongs in doc/ or .github/, or in issue/PR: {relative}")
        if len(path.parts) == 2 and path.parts[0] == "doc" and path.name.casefold() in TEMPORARY_DOC_NAMES:
            errors.append(f"Transient Markdown is not a durable deliverable: {relative}")
        if path.parts[:2] == (".github", "workflows"):
            errors.append(f"Markdown is not a workflow definition: {relative}")


def validate_python_docstrings(paths: list[str], errors: list[str]) -> None:
    """Require module and public API docstrings for tracked Python files."""
    for relative in paths:
        if not relative.endswith(".py"):
            continue
        try:
            tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"), filename=relative)
        except (OSError, SyntaxError, UnicodeError) as exc:
            errors.append(f"Cannot parse Python source {relative}: {exc}")
            continue
        if not ast.get_docstring(tree):
            errors.append(f"Missing Python module docstring: {relative}")
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if node.name.startswith("_") or node.name.startswith("test_"):
                continue
            if not ast.get_docstring(node):
                errors.append(f"Missing public API docstring: {relative}:{node.lineno} {node.name}")


def run_policy_regressions() -> bool:
    """Exercise positive and negative policy fixtures under the existing CI job."""
    suite = unittest.defaultTestLoader.discover(
        start_dir=str(Path(__file__).resolve().parent), pattern="test_check_repo.py"
    )
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


def main() -> int:
    """Run scaffold validation and policy regression cases with honest status."""
    errors: list[str] = []
    try:
        files = get_project_files()
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    validate_scaffold(errors)
    validate_paths(files, errors)
    validate_python_docstrings(files, errors)
    if not run_policy_regressions():
        errors.append("Policy regression suite failed")
    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print("PASS: tracked-file scaffold, artifact/Markdown policy and regression tests")
    print("NOT RUN: CNN/VGA RTL, Verilator, integration, synthesis and PPA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
