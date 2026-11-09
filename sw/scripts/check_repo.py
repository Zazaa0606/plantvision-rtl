"""Validate the PlantVision scaffold, documentation placement and Python docstrings.

This lightweight check runs on GitHub Actions without RTL toolchains. It cannot
prove that CNN inference, VGA timing, simulation or synthesis is correct.
"""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = (
    "README.md",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "Makefile",
    "doc/spec/PlantVision_RTL_SPEC_v0.3.md",
    ".github/workflows/repo-check.yml",
    "rtl/common/.gitkeep",
    "rtl/pa1/.gitkeep",
    "rtl/pa2/.gitkeep",
    "tb/.gitkeep",
    "sim/.gitkeep",
    "synth/reports/.gitkeep",
    "sw/harness/.gitkeep",
    "sw/model/.gitkeep",
    "data/.gitkeep",
)
ROOT_MARKDOWN = frozenset({"README.md", "AGENTS.md", "CONTRIBUTING.md"})
THROWAWAY_MARKDOWN = frozenset({
    "notes", "note", "todo", "todos", "scratch", "temp", "tmp",
    "summary", "handoff", "draft", "random",
})
FORBIDDEN_TRACKED_PREFIXES = (
    "data/raw/", "data/processed/", "weights/", "models/",
    "checkpoints/", "sim/generated/", "sim/output/",
)
FORBIDDEN_TRACKED_SUFFIXES = (
    ".zip", ".7z", ".tar", ".pt", ".pth", ".onnx",
    ".pem", ".key", ".vcd", ".fst",
)


def get_project_files() -> list[str]:
    """Return Git-tracked files, with a source-archive fallback when Git is absent."""
    try:
        result = subprocess.run(
            ["git", "ls-files", "--cached", "-z"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        return sorted(
            name.decode("utf-8") for name in result.stdout.split(b"\0") if name
        )
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            path.relative_to(ROOT).as_posix()
            for path in ROOT.rglob("*")
            if path.is_file() and ".git" not in path.parts
        )


def validate_scaffold(errors: list[str]) -> None:
    """Check the required project layout and the current specification version."""
    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            errors.append(f"Missing required scaffold file: {relative}")
    spec_path = ROOT / "doc/spec/PlantVision_RTL_SPEC_v0.3.md"
    if spec_path.is_file():
        spec = spec_path.read_text(encoding="utf-8").lower()
        if not all(term in spec for term in ("v0.3", "vga", "ppa")):
            errors.append("Specification v0.3 is missing version/VGA/PPA markers")


def validate_paths(paths: list[str], errors: list[str]) -> None:
    """Reject unscoped Markdown and accidentally tracked research/build artifacts."""
    for relative in paths:
        path = Path(relative)
        if relative.startswith(FORBIDDEN_TRACKED_PREFIXES):
            errors.append(f"Generated/private data must not be tracked: {relative}")
        if relative.lower().endswith(FORBIDDEN_TRACKED_SUFFIXES):
            errors.append(f"Binary/generated artifact must not be tracked: {relative}")
        if path.suffix.lower() != ".md":
            continue
        if len(path.parts) == 1 and relative not in ROOT_MARKDOWN:
            errors.append(f"Root Markdown requires maintainer approval: {relative}")
        if path.name.lower().removesuffix(".md") in THROWAWAY_MARKDOWN:
            errors.append(f"Put transient notes in issue/PR, not Markdown: {relative}")
        if len(path.parts) > 1 and path.parts[0] not in {"doc", ".github"}:
            errors.append(f"Put durable Markdown in doc/ or issue/PR: {relative}")
        if path.parts[:2] == (".github", "workflows"):
            errors.append(f"Markdown is not a workflow definition: {relative}")


def validate_python_docstrings(paths: list[str], errors: list[str]) -> None:
    """Require module and public API docstrings in tracked Python sources."""
    for relative in paths:
        if not relative.endswith(".py"):
            continue
        try:
            tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"), filename=relative)
        except (SyntaxError, UnicodeError) as exc:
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


def main() -> int:
    """Run all scaffold policies and return a nonzero status for violations."""
    errors: list[str] = []
    files = get_project_files()
    validate_scaffold(errors)
    validate_paths(files, errors)
    validate_python_docstrings(files, errors)
    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print("PASS: repository layout, Markdown scope and Python docstrings only")
    print("NOT RUN: RTL simulation, CNN accuracy, VGA waveform and PPA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
