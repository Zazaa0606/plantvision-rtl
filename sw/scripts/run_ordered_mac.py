"""Run the synthetic ordered INT32 overflow regression for PA1 and PA2.

Compile the existing tb_ordered_mac without modifying the RTL or testbench.
Require every expected directed case and the exact aggregate PASS marker.
No trained ROMs, images, private data, or official TEST are accessed.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
TB = ROOT / "tb" / "tb_ordered_mac.sv"


def executable(name: str) -> str:
    """Resolve a simulator from its environment override or executable path."""
    override = os.getenv(name.upper())
    if override:
        resolved = shutil.which(override)
        if resolved:
            return resolved
        if Path(override).is_file():
            return str(Path(override).resolve())
        raise FileNotFoundError(f"{name.upper()}={override} not found")
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt" and name in ("iverilog", "vvp"):
        for directory in (Path(r"C:\iverilog\bin"), Path(r"C:\Program Files\iverilog\bin")):
            candidate = directory / f"{name}.exe"
            if candidate.is_file():
                return str(candidate)
    raise FileNotFoundError(f"{name} not found; install it or set {name.upper()}")


def expected_lines(lanes: int) -> set[str]:
    """Enumerate all 24 distinct signed boundary and control cases."""
    return {
        f"CASE_PASS lanes={lanes} stage={stage} tap={tap} high={high} abort={abort}"
        for stage, taps in ((0, (4, 7)), (1, (4, 7)), (2, (0,)), (3, (8,)))
        for tap in taps
        for high in (0, 1)
        for abort in (0, 1)
    }


def check_output(output: str, lanes: int) -> None:
    """Reject missing, duplicate, unexpected, or incorrectly summarized cases."""
    cases = [line.strip() for line in output.splitlines() if line.startswith("CASE_PASS ")]
    expected = expected_lines(lanes)
    marker = f"ORDERED_MAC_PASS lanes={lanes} cases=24 aborts=12 controls=12"
    summaries = [line.strip() for line in output.splitlines() if line.startswith("ORDERED_MAC_PASS ")]
    if len(cases) != len(expected) or set(cases) != expected or summaries != [marker]:
        raise RuntimeError(
            f"PA{1 if lanes == 1 else 2}: incomplete or duplicated ordered MAC evidence"
        )


def run_variant(simulator: str, lanes: int, work: Path, sources: list[str]) -> None:
    """Compile and simulate one lane configuration with the selected tool."""
    flags = ["-DPA1"] if lanes == 1 else []
    if simulator == "icarus":
        binary = work / f"ordered_l{lanes}.vvp"
        compile_cmd = [executable("iverilog"), "-g2012", "-Wall", *flags,
                       "-s", "tb_ordered_mac", "-o", str(binary), *sources]
        run_cmd = [executable("vvp"), str(binary)]
    else:
        obj = work / f"obj_l{lanes}"
        compile_cmd = [executable("verilator"), "--binary", "--timing", "-Wno-fatal",
                       "-j", "2", *flags, "--top-module", "tb_ordered_mac",
                       "--Mdir", str(obj), *sources]
        binary = obj / ("Vtb_ordered_mac.exe" if os.name == "nt" else "Vtb_ordered_mac")
        run_cmd = [str(binary)]

    subprocess.run(compile_cmd, cwd=ROOT, check=True, timeout=300)
    result = subprocess.run(run_cmd, cwd=ROOT, check=True, timeout=180,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    print(result.stdout, end="", flush=True)
    check_output(result.stdout, lanes)


def main() -> int:
    """Run both variants and return a nonzero status on any failed check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", choices=("icarus", "verilator"), default="icarus")
    args = parser.parse_args()
    try:
        sources = [str(p) for folder in ("common", "pa1", "pa2")
                   for p in sorted((ROOT / "rtl" / folder).glob("*.sv"))]
        if not all(list((ROOT / "rtl" / folder).glob("*.sv")) for folder in ("common", "pa1", "pa2")):
            raise FileNotFoundError("Incomplete RTL source tree")
        if not TB.is_file():
            raise FileNotFoundError(str(TB))
        sources.append(str(TB))
        with tempfile.TemporaryDirectory(prefix="plantvision_ordered_mac_") as tmp:
            for lanes in (1, 4):
                run_variant(args.simulator, lanes, Path(tmp), sources)
        print(f"ORDERED_MAC_REGRESSION_PASS simulator={args.simulator} variants=2 total_cases=48")
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired,
            RuntimeError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.stdout:
            print(exc.stdout, file=sys.stderr)
        print(f"ORDERED_MAC_REGRESSION_FAIL {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
