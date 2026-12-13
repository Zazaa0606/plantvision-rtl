"""Run Yosys PA1 synthesis, preserving tool logs and a machine-readable report.

Generic cell stats are NOT SKY130 physical area/timing/power. For actual
SKY130 mapping set SKY130_LIB to the instructor's verified typical .lib and
run make synth-sky130. No area/clock/power figure is invented on generic runs.

The default candidate is 32x32 RGB 3->4->8, two-class. Small 4x4 2->2->3
is available only as a fast diagnostic, never a nominal PPA baseline.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


RTL_FILES = (
    "rtl/common/plantvision_mac_s8.sv",
    "rtl/common/plantvision_relu_q24.sv",
    "rtl/pa1/plantvision_conv_pa1.sv",
    "rtl/pa1/plantvision_conv1_pool_pa1.sv",
    "rtl/pa1/plantvision_tiny_cnn_pa1.sv",
)
TOP = "plantvision_tiny_cnn_pa1"


def wsl_path(path: Path, distro: str) -> str:
    """Convert an existing Windows path to a mountable Ubuntu WSL path."""
    result = subprocess.run(
        ["wsl.exe", "-d", distro, "--", "wslpath", "-a", str(path.resolve()).replace("\\", "/")],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


def determine_runner(repo: Path, output: Path) -> tuple[list[str], str, str]:
    """Return tool prefix plus Yosys-visible paths and declared version."""
    explicit = os.environ.get("YOSYS")
    native = explicit or shutil.which("yosys")
    if native:
        version = subprocess.run(
            [native, "-V"], check=True, capture_output=True, text=True
        ).stdout.strip()
        return [native], str(repo).replace("\\", "/"), version

    if os.name == "nt" and shutil.which("wsl.exe"):
        distro = os.getenv("WSL_DISTRO", "Ubuntu-24.04")
        command = ["wsl.exe", "-d", distro, "--", "yosys"]
        version = subprocess.run(
            [*command, "-V"], check=True, capture_output=True, text=True
        ).stdout.strip()
        return command, wsl_path(repo, distro), version
    raise FileNotFoundError("Yosys not found. Install it or use Ubuntu WSL2.")


def yosys_visible_file(path: Path, command: list[str], distro: str) -> str:
    """Translate a source path when Yosys runs through WSL."""
    if command[0].lower().endswith("wsl.exe"):
        return wsl_path(path, distro)
    return str(path.resolve()).replace("\\", "/")


def quote_yosys(path: str) -> str:
    """Escape paths in Yosys scripts without allowing extra commands."""
    if any(c in path for c in ("\n", "\r", '"')):
        raise ValueError("Unsafe script path")
    return f'"{path}"'


def build_script(root: str, size: str, flow: str, liberty: str | None) -> str:
    """Build the Yosys script for the requested synthesis flow and shape."""
    source = " ".join(quote_yosys(f"{root}/{name}") for name in RTL_FILES)
    instructions = [f"read_verilog -sv {source}"]
    if size == "small":
        instructions.append(
            f"chparam -set IMG_W 4 -set IMG_H 4 -set C0 2 "
            f"-set C1 2 -set C2 3 {TOP}"
        )
    instructions.extend((
        f"hierarchy -check -top {TOP}",
        f"synth -flatten -top {TOP} -noabc",
    ))
    if flow == "sky130":
        if not liberty:
            raise ValueError("SKY130_LIB is required for sky130 mapping")
        lib = quote_yosys(liberty)
        instructions.extend((
            f"dfflibmap -liberty {lib}",
            f"abc -liberty {lib}",
            f"stat -liberty {lib}",
        ))
    else:
        instructions.append("stat")
    instructions.append("ltp -noff")
    return "\n".join(instructions) + "\n"


def extract_summary(log: str) -> dict:
    """Read the LAST statistics section (after full flatten and mapping)."""
    match = list(re.finditer(r"^=== [^\n]+ ===\s*$", log, re.M))
    tail = log[match[-1].start():] if match else log
    # Capture both Yosys generic primitives and mapped Liberty cell names.
    # Only the cell-count block of the LAST stat section is authoritative.
    stat_cells = list(re.finditer(r"Number of cells:\s*(\d+)", tail))
    declared = int(stat_cells[-1].group(1)) if stat_cells else None
    cell_types: dict[str, int] = {}
    if stat_cells:
        following = tail[stat_cells[-1].end():].splitlines()
        found_rows = False
        for line in following:
            match_cell = re.fullmatch(r"\s+(\S+)\s+(\d+)\s*", line)
            if match_cell:
                found_rows = True
                name = match_cell.group(1).lstrip("\\")
                cell_types[name] = cell_types.get(name, 0) + int(match_cell.group(2))
            elif found_rows:
                break
            elif line.strip():
                break
    counts = {name: count for name, count in cell_types.items() if name.startswith("$_")}
    flipflops = sum(
        int(count) for name, count in counts.items()
        if name.startswith(("$_DFF", "$_SDFF", "$_DFFE", "$_ADFF"))
    )
    # Yosys may quote/escape module identifiers. The module's area must
    # match this top; unrelated area lines cannot satisfy the PPA gate.
    area_matches = re.findall(
        r"Chip area for module\s+([^:\n]+):\s*([^\s]+)", tail
    )
    top_areas = [
        value for module, value in area_matches
        if module.strip().strip("'\\\"").lstrip("\\") == TOP
    ]
    try:
        area = float(top_areas[-1]) if top_areas else None
    except ValueError:
        area = None
    logic_depth = re.findall(r"length=(\d+)", tail)
    return {
        "generic_or_mapped_cell_total": declared,
        "flipflop_primitive_count": flipflops or None,
        "cell_breakdown": cell_types,
        "liberty_area_if_mapped": area,
        "yosys_ltp_logic_depth": int(logic_depth[-1]) if logic_depth else None,
    }




def inspect_sky130_liberty(path: Path) -> tuple[dict, set[str]]:
    """Fingerprint a SKY130 typical-corner Liberty before permitting mapping.

    A local file is not proof of instructor approval or the foundry's PVT
    conditions: the filename/library ID, SHA256 and cell catalog are recorded
    so reviewers can compare against their approved reference.
    """
    if not path.is_file():
        raise FileNotFoundError(f"SKY130_LIB file does not exist: {path}")
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    library = re.search(r"""\blibrary\s*\(\s*["']?([\w.-]+)["']?\s*\)""", text)
    if not library:
        raise ValueError("SKY130_LIB lacks a readable Liberty library identity")
    identity = library.group(1)
    corner_identity = identity.lower()
    if "sky130" not in identity.lower() or not re.search(
        r"(?:^|[_-])tt(?:[_-]|$)", corner_identity
    ):
        raise ValueError(
            "SKY130_LIB is not identifiable as a SKY130 typical (tt) Liberty library"
        )
    cells = set(re.findall(r"""\bcell\s*\(\s*["']?([\w$.-]+)["']?\s*\)""", text))
    if not cells:
        raise ValueError("SKY130_LIB has no parseable standard-cell definitions")
    evidence = {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "library_name": identity,
        "declared_cell_types": len(cells),
        "corner_label": "tt (Liberty-declared identity; approval not independently verified)",
    }
    return evidence, cells


def validate_mapped_statistics(stats: dict, liberty_cells: set[str]) -> float:
    """Fail closed if Yosys did not provide a complete mapped-cell area."""
    total = stats["generic_or_mapped_cell_total"]
    area = stats["liberty_area_if_mapped"]
    if not isinstance(total, int) or total <= 0:
        raise RuntimeError("SKY130 mapping has no valid top-level cell count")
    if area is None or not math.isfinite(area) or area <= 0:
        raise RuntimeError(
            "SKY130 mapped stat did not report finite positive top-level chip area"
        )
    breakdown = stats["cell_breakdown"]
    if not breakdown or sum(breakdown.values()) != total:
        raise RuntimeError("SKY130 mapped cell breakdown is absent or incomplete")
    unknown = {
        name: count for name, count in breakdown.items()
        if name.lstrip("\\") not in liberty_cells
    }
    if unknown:
        examples = ", ".join(sorted(unknown)[:4])
        raise RuntimeError(
            "SKY130 mapped netlist retains unmapped/non-Liberty cells: "
            f"{examples}"
        )
    return float(area)


def main() -> int:
    """Run the selected synthesis flow and validate its report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", choices=("generic", "sky130"), default="generic")
    parser.add_argument("--size", choices=("nominal", "small"), default="nominal")
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    output = repo / "build" / "synth"
    output.mkdir(parents=True, exist_ok=True)
    stem = f"pa1_{args.size}_{args.flow}"
    log_path = output / (stem + ".log")
    script_path = output / (stem + ".ys")
    json_path = output / (stem + ".json")
    distro = os.getenv("WSL_DISTRO", "Ubuntu-24.04")
    report = {
        "status": "IN_PROGRESS",
        "top": TOP, "flow": args.flow, "size": args.size,
        "dimensions": ([32, 32, 3, 4, 8] if args.size == "nominal"
                       else [4, 4, 2, 2, 3]),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sky130_area_um2": None,
        "fmax_hz": None, "dynamic_power_w": None,
        "provisional": True,
        "limitations": "No PPA comparison with PA2. In generic mode cell primitives "
                       "are not SKY130 area/FPGA LUTs; no physical timing or power.",
    }
    json_path.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    try:
        if not all((repo / p).is_file() for p in RTL_FILES):
            raise FileNotFoundError("One or more PA1 RTL modules are missing")
        command, root_path, version = determine_runner(repo, output)
        report["yosys_version"] = version
        liberty = os.getenv("SKY130_LIB")
        if args.flow == "sky130":
            if not liberty:
                raise FileNotFoundError(
                    "SKY130_LIB not set. Provide the instructor's typical corner "
                    "SKY130 standard-cell .lib. Generic stats are NOT SKY130 area."
                )
            lib_path = Path(liberty)
            if not lib_path.is_file():
                raise FileNotFoundError(f"SKY130_LIB file does not exist: {liberty}")
            provenance, allowed_cells = inspect_sky130_liberty(lib_path)
            report["liberty_provenance"] = provenance
            liberty = yosys_visible_file(lib_path, command, distro)
        script = build_script(root_path, args.size, args.flow, liberty)
        script_path.write_text(script, encoding="utf-8")
        script_for_tool = yosys_visible_file(script_path, command, distro)
        call = [*command, "-Q", "-T", "-s", script_for_tool]
        print(f"YOSYS_START flow={args.flow} size={args.size} version={version}", flush=True)
        with log_path.open("w", encoding="utf-8", errors="replace") as logfile:
            subprocess.run(
                call, stdout=logfile, stderr=subprocess.STDOUT,
                timeout=args.timeout, check=True,
            )
        raw = log_path.read_text(encoding="utf-8", errors="replace")
        stats = extract_summary(raw)
        if stats["generic_or_mapped_cell_total"] is None:
            raise RuntimeError("Yosys completed but no final cell statistics found")
        report["statistics"] = stats
        if args.flow == "sky130":
            report["sky130_area_um2"] = validate_mapped_statistics(
                stats, allowed_cells
            )
        report["status"] = "PASS"
        print(f"YOSYS_PASS cells={stats['generic_or_mapped_cell_total']} "
              f"ff={stats['flipflop_primitive_count']} "
              f"logic_depth={stats['yosys_ltp_logic_depth']}", flush=True)
        if args.flow == "generic":
            print("GENERIC_ONLY: no SKY130 area, true Fmax or dynamic power.", flush=True)
        return 0
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired, RuntimeError) as error:
        report["status"] = "FAILED"
        report["error"] = str(error)
        if log_path.is_file():
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-18:]
            print("\n".join(tail), file=sys.stderr)
        print(f"YOSYS_FAIL {error}", file=sys.stderr)
        return 2
    finally:
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"YOSYS_REPORT {json_path}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
