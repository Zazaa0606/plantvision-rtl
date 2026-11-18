"""Icarus developer raster/frame smoke and full PA2 CNN/VGA top elaboration."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

from run_pa2_conv4_independent import executable

ROOT = Path(__file__).resolve().parents[2]
VGA = ROOT / "rtl/common/plantvision_vga_640x480.sv"
TB = ROOT / "tb/tb_vga_timing_developer.sv"
TOP_SOURCES = (
    ROOT / "rtl/common/plantvision_mac_s8.sv",
    ROOT / "rtl/common/plantvision_relu_q24.sv",
    VGA,
    ROOT / "rtl/pa2/plantvision_conv4_pa2.sv",
    ROOT / "rtl/pa2/plantvision_conv1_pool_pa2.sv",
    ROOT / "rtl/pa2/plantvision_tiny_cnn_pa2.sv",
    ROOT / "rtl/pa2/plantvision_pa2_vga_top.sv",
)


def main() -> int:
    try:
        for path in (VGA, TB, *TOP_SOURCES):
            if not path.is_file():
                raise FileNotFoundError(str(path))
        iverilog, vvp = executable("iverilog"), executable("vvp")
        with tempfile.TemporaryDirectory(prefix="plantvision_vga_") as folder:
            sim = str(Path(folder) / "timing.vvp")
            top = str(Path(folder) / "top.vvp")
            subprocess.run(
                [iverilog, "-g2012", "-Wall", "-s", "tb_vga_timing_developer",
                 "-o", sim, str(VGA), str(TB)],
                cwd=ROOT, check=True, timeout=60)
            subprocess.run([vvp, sim], cwd=ROOT, check=True, timeout=60)
            subprocess.run(
                [iverilog, "-g2012", "-Wall", "-s", "plantvision_pa2_vga_top",
                 "-o", top, *(str(p) for p in TOP_SOURCES)],
                cwd=ROOT, check=True, timeout=60)
            print("PA2_VGA_TOP_ELAB_PASS structural_only", flush=True)
    except (FileNotFoundError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired) as exc:
        print(f"PA2_VGA_SMOKE_FAIL: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
