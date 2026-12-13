"""Run the separately authored PA1 SystemVerilog self-checking testbench.

The 4x4 and 32x32 shapes use synthetic image/weight ROMs and independently
calculated golden scores. No training data or private ROM files are needed.
This is implementer/AI verification, not human D2 sign-off.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


MODULES = (
    "tb/tb_pa1_cnn_independent.sv",
    "rtl/pa1/plantvision_tiny_cnn_pa1.sv",
    "rtl/pa1/plantvision_conv1_pool_pa1.sv",
    "rtl/pa1/plantvision_conv_pa1.sv",
    "rtl/common/plantvision_relu_q24.sv",
    "rtl/common/plantvision_mac_s8.sv",
)


def find_executable(name: str, env_var: str) -> Path:
    """Honor explicit tool override and locate Windows Icarus if not in PATH."""
    candidate = os.getenv(env_var) or shutil.which(name)
    if candidate:
        executable = Path(candidate)
        if executable.is_file():
            return executable.resolve()
        if shutil.which(candidate):
            return Path(shutil.which(candidate) or candidate)
        raise FileNotFoundError(f"{env_var}={candidate!r} does not exist")

    if os.name == "nt":
        for directory in (Path(r"C:\iverilog\bin"), Path(r"C:\Program Files\iverilog\bin")):
            suffix = name + ".exe"
            if (directory / suffix).is_file():
                return (directory / suffix)
    raise FileNotFoundError(
        f"Missing {name}; install Icarus Verilog or set {env_var} explicitly"
    )


def run(repo: Path, mode: str) -> None:
    """Compile/execute a single self-checking shape, propagating nonzero errors."""
    compiler = find_executable("iverilog", "IVERILOG")
    runner = find_executable("vvp", "VVP")
    if not all((repo / name).is_file() for name in MODULES):
        missing = [name for name in MODULES if not (repo / name).is_file()]
        raise FileNotFoundError(f"Missing RTL inputs: {missing}")

    with tempfile.TemporaryDirectory(prefix=f"pv_sim_{mode}_") as folder:
        executable = Path(folder) / "pa1_independent.vvp"
        defines = ["-DPA1_FULL_SIZE"] if mode == "full" else []
        build_cmd = [
            str(compiler), "-g2012", "-Wall", *defines,
            "-s", "tb_pa1_cnn_independent", "-o", str(executable),
            *(str(repo / name) for name in MODULES),
        ]
        subprocess.run(build_cmd, cwd=repo, check=True)
        print(f"RTL_BUILD_PASS mode={mode}", flush=True)
        subprocess.run([str(runner), str(executable)], cwd=repo, check=True)
        print(f"RTL_SIM_PASS mode={mode}", flush=True)


def main() -> int:
    """Parse the requested simulation case and run the RTL regression."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("both", "small", "full"), default="both")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    try:
        for mode in (("small", "full") if args.case == "both" else (args.case,)):
            run(repo, mode)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"RTL_SIM_FAIL {exc}", file=sys.stderr)
        return 2
    print("RTL_SIM_ALL_PASS independent-ai-author self-check synthetic only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())