from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
required = [
    "README.md", "Makefile", "CONTRIBUTING.md", "AGENTS.md",
    "doc/spec/PlantVision_RTL_SPEC_v0.3.md", ".github/workflows/repo-check.yml",
    "rtl/pa1/.gitkeep", "rtl/pa2/.gitkeep", "rtl/common/.gitkeep",
    "tb/.gitkeep", "sim/.gitkeep", "synth/reports/.gitkeep",
    "sw/harness/.gitkeep", "sw/model/.gitkeep", "data/.gitkeep",
]
missing = [p for p in required if not (root / p).is_file()]
if missing:
    print("MISSING:", ", ".join(missing), file=sys.stderr)
    sys.exit(1)
spec = (root / "doc/spec/PlantVision_RTL_SPEC_v0.3.md").read_text(encoding="utf-8")
if not all(word in spec.lower() for word in ("v0.2", "vga", "ppa")):
    print("SPEC text failed validation", file=sys.stderr)
    sys.exit(1)
for bad in ("data/raw", "data/processed", "weights", "models", "checkpoints"):
    if (root / bad).exists():
        print("FORBIDDEN tracked/local directory:", bad, file=sys.stderr)
        sys.exit(1)
print("PASS: scaffold/spec presence ONLY — not RTL functional verification")
