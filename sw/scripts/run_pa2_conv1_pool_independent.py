"""Independent synthetic PA2 Conv1 -> Q24/ReLU -> streaming MaxPool check.

Runs 4x4 (3->2) and nominal 32x32 (3->4) with real four-port registered
activation/weight ROMs and a separate scalar convolution + max-pool oracle.
Never reads trained weights, datasets, images, or implementer smoke vectors.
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
    ROOT / "rtl/common/plantvision_relu_q24.sv",
    ROOT / "rtl/pa2/plantvision_conv1_pool_pa2.sv",
    ROOT / "tb/tb_pa2_conv1_pool_independent.sv",
)


def tool(name: str) -> str:
    """Resolve a simulator executable, honoring the environment override."""
    override = os.getenv(name.upper())
    if override:
        path = shutil.which(override) or override
        if not Path(path).is_file():
            raise FileNotFoundError(f"{name.upper()}={override} not found")
        return str(path)
    found = shutil.which(name)
    if found:
        return found
    for folder in (Path(r"C:\iverilog\bin"), Path(r"C:\Program Files\iverilog\bin")):
        item = folder / f"{name}.exe"
        if item.is_file():
            return str(item)
    raise FileNotFoundError(f"{name} unavailable; set {name.upper()}")


def main() -> int:
    """Run the Conv1 and pool verification entrypoint and return its exit status."""
    try:
        for source in SOURCES:
            if not source.is_file():
                raise FileNotFoundError(str(source))
        iverilog, vvp = tool("iverilog"), tool("vvp")
        with tempfile.TemporaryDirectory(prefix="pa2_conv1_pool_independent_") as directory:
            for label, defines in (
                ("4x4_c3_oc2", ()),
                ("32x32_c3_oc4", ("-DPA2_POOL_32",)),
            ):
                binary = Path(directory) / f"tb_{label}.vvp"
                subprocess.run(
                    [
                        iverilog, "-g2012", "-Wall", *defines,
                        "-s", "tb_pa2_conv1_pool_independent",
                        "-o", str(binary), *(str(p) for p in SOURCES),
                    ],
                    cwd=ROOT,
                    check=True,
                    timeout=60,
                )
                print(f"PA2_POOL_INDEPENDENT_BUILD_PASS {label}", flush=True)
                subprocess.run(
                    [vvp, str(binary)],
                    cwd=ROOT,
                    check=True,
                    timeout=180,
                )
                print(f"PA2_POOL_INDEPENDENT_SIM_PASS {label} synthetic_only", flush=True)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        print(f"PA2_POOL_INDEPENDENT_FAIL {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
