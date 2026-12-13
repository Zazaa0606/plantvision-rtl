"""Independent synthetic four-lane PA2 full CNN acceptance TB runner.

Runs scalar reference convolution, pool, GAP, FC and exact ROM protocol checks.
No raw research data, trained ROMs, model weights or developer smoke sources.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    ROOT / "rtl/common/plantvision_mac_s8.sv",
    ROOT / "rtl/common/plantvision_relu_q24.sv",
    ROOT / "rtl/pa2/plantvision_conv4_pa2.sv",
    ROOT / "rtl/pa2/plantvision_conv1_pool_pa2.sv",
    ROOT / "rtl/pa2/plantvision_tiny_cnn_pa2.sv",
    ROOT / "tb/tb_pa2_full_cnn_independent.sv",
)


def executable(name: str) -> str:
    """Resolve the requested simulator tool or its environment override."""
    override = os.getenv(name.upper())
    if override:
        found = shutil.which(override) or override
        if not Path(found).is_file():
            raise FileNotFoundError(f"{name.upper()}={override} not found")
        return str(found)
    found = shutil.which(name)
    if found:
        return found
    for folder in (Path(r"C:\iverilog\bin"), Path(r"C:\Program Files\iverilog\bin")):
        candidate = folder / f"{name}.exe"
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"{name} missing, set {name.upper()}")


def main() -> int:
    """Run the independent full CNN synthetic regression and return its status."""
    try:
        for path in SOURCES:
            if not path.is_file():
                raise FileNotFoundError(str(path))
        iverilog, vvp = executable("iverilog"), executable("vvp")
        with tempfile.TemporaryDirectory(prefix="plantvision_pa2_full_independent_") as tempdir:
            for label, flags, timeout in (
                ("4x4_c3_c2_c3", (), 60),
                ("32x32_c3_c4_c8", ("-DPA2_FULL_32",), 180),
            ):
                binary = Path(tempdir) / f"{label}.vvp"
                subprocess.run(
                    [
                        iverilog, "-g2012", "-Wall", *flags,
                        "-s", "tb_pa2_full_cnn_independent",
                        "-o", str(binary), *(str(s) for s in SOURCES),
                    ],
                    check=True, cwd=ROOT, timeout=60,
                )
                print(f"PA2_FULL_INDEPENDENT_BUILD_PASS {label}", flush=True)
                subprocess.run([vvp, str(binary)], cwd=ROOT, check=True, timeout=timeout)
                print(f"PA2_FULL_INDEPENDENT_SIM_PASS {label} synthetic_only", flush=True)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f"PA2_FULL_INDEPENDENT_FAIL {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
