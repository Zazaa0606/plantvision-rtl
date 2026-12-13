"""Run independent synthetic bit-exact + protocol verification of PA2 Conv4.

Usage: python sw/scripts/run_pa2_conv4_independent.py
Requires Icarus Verilog (IVERILOG/VVP optional executable-path overrides).
Never reads training images, trained model weights, or Nông Lâm assets.
This verifies only the 4-lane convolution block, not full CNN or PPA.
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
    ROOT / "rtl/pa2/plantvision_conv4_pa2.sv",
    ROOT / "tb/tb_pa2_conv4_independent.sv",
)
COMPARE_SOURCES = (
    ROOT / "rtl/pa2/plantvision_conv4_pa2.sv",
    ROOT / "rtl/pa1/plantvision_conv_pa1.sv",
    ROOT / "rtl/common/plantvision_mac_s8.sv",
    ROOT / "tb/tb_pa2_pa1_cycle_compare.sv",
)


def executable(name: str) -> str:
    """Resolve a required simulator executable using its configured override."""
    supplied = os.getenv(name.upper())
    if supplied:
        target = shutil.which(supplied) or supplied
        if not Path(target).is_file():
            raise FileNotFoundError(f"{name.upper()}={supplied} not found")
        return str(target)
    found = shutil.which(name)
    if found:
        return found
    for directory in (Path(r"C:\iverilog\bin"), Path(r"C:\Program Files\iverilog\bin")):
        candidate = directory / f"{name}.exe"
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"{name} is missing; install Icarus or set {name.upper()}")


def main() -> int:
    """Compile and execute the PA2 convolution verification cases."""
    try:
        for source in (*SOURCES, *COMPARE_SOURCES):
            if not source.is_file():
                raise FileNotFoundError(str(source))
        with tempfile.TemporaryDirectory(prefix="plantvision_pa2_independent_") as directory:
            for label, flags, channels, out_channels in (
                ("4x4_c1", ["-DPA2_C1"], 1, 2),
                ("4x4_c3", [], 3, 2),
                ("32x32_c3_oc4", ["-DPA2_LARGE"], 3, 4),
            ):
                binary = Path(directory) / f"pa2_conv4_{label}.vvp"
                compile_cmd = [
                    executable("iverilog"), "-g2012", "-Wall",
                    *flags,
                    "-s", "tb_pa2_conv4_independent", "-o", str(binary),
                    *(str(source) for source in SOURCES),
                ]
                subprocess.run(compile_cmd, cwd=ROOT, check=True, timeout=60)
                print(f"PA2_INDEPENDENT_BUILD_PASS {label} IN_C={channels} OUT_C={out_channels}", flush=True)
                subprocess.run(
                    [executable("vvp"), str(binary)], cwd=ROOT, check=True,
                    timeout=180 if label.startswith("32x32") else 60,
                )
                print(f"PA2_INDEPENDENT_SIM_PASS {label} IN_C={channels} OUT_C={out_channels} synthetic_only", flush=True)
                if label.startswith("32x32"):
                    continue
                cycle_binary = Path(directory) / f"pa1_vs_pa2_c{channels}.vvp"
                cycle_cmd = [
                    executable("iverilog"), "-g2012", "-Wall",
                    *flags,
                    "-s", "tb_pa2_pa1_cycle_compare", "-o", str(cycle_binary),
                    *(str(source) for source in COMPARE_SOURCES),
                ]
                subprocess.run(cycle_cmd, cwd=ROOT, check=True, timeout=60)
                subprocess.run(
                    [executable("vvp"), str(cycle_binary)],
                    cwd=ROOT, check=True, timeout=60,
                )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f"PA2_INDEPENDENT_FAIL {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
