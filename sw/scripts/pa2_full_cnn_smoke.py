"""Developer-side full CNN PA2 regression with four synchronous ROM ports.

Reuses PA1 synthetic fixture and independent scalar/PyTorch golden generator.
Both convolution engines are PA2 4-lane kernels. This is NOT independent
human acceptance, physical multiport SRAM evidence, or mapped PPA.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

import pa1_full_cnn_smoke as baseline
from run_pa2_conv4_independent import executable


def changed(tb: str, old: str, new: str) -> str:
    """Replace an expected PA1 template span, failing if the span is absent."""
    if old not in tb:
        raise AssertionError(f"Missing expected PA1 template span: {old[:80]}")
    return tb.replace(old, new)


tb = changed(baseline.TB, "plantvision_tiny_cnn_pa1 #(", "plantvision_tiny_cnn_pa2 #(")
tb = changed(tb,
    "wire img_req_o,c1_weight_req_o,c1_bias_req_o;\n"
    "  wire c2_weight_req_o,c2_bias_req_o,fc_weight_req_o,fc_bias_req_o;",
    "wire [3:0] img_req_o,c1_weight_req_o,c2_weight_req_o;\n"
    "  wire c1_bias_req_o,c2_bias_req_o,fc_weight_req_o,fc_bias_req_o;")
tb = changed(tb,
    "wire [AA-1:0] img_addr_o;\n"
    "  wire [A1-1:0] c1_weight_addr_o;",
    "wire [4*AA-1:0] img_addr_o;\n"
    "  wire [4*A1-1:0] c1_weight_addr_o;")
tb = changed(tb, "wire [A2-1:0] c2_weight_addr_o;",
                  "wire [4*A2-1:0] c2_weight_addr_o;")
tb = changed(tb,
    "reg signed [7:0] img_data_i=0,c1_weight_data_i=0;\n"
    "  reg signed [7:0] c2_weight_data_i=0,fc_weight_data_i=0;",
    "reg signed [31:0] img_data_i=0,c1_weight_data_i=0,c2_weight_data_i=0;\n"
    "  reg signed [7:0] fc_weight_data_i=0;")
tb = changed(tb,
    "start_i = ((cycles%131)==0);",
    "start_i = ((cycles%131)==0 && dut.state != 4'd8);")

for name, req, addr, data, mem, aw, total, counter in (
    ("IMG", "img_req_o", "img_addr_o", "img_data_i", "imgmem", "AA", "AD", "conv1_access"),
    ("C1W", "c1_weight_req_o", "c1_weight_addr_o", "c1_weight_data_i", "w1mem", "A1", "C1WD", None),
    ("C2W", "c2_weight_req_o", "c2_weight_addr_o", "c2_weight_data_i", "w2mem", "A2", "C2WD", "conv2_access"),
):
    # Replace a PA1 single-port synchronous block with 4 separate registered
    # ports. Packed lane k always occupies [k*8 +: 8].
    original = "    if (" + req + ") begin\n"
    if name == "IMG":
        original += (
            "      if (img_addr_o>=AD) $fatal(1,\"IMG OOB\");\n"
            "      img_data_i<=imgmem[img_addr_o];conv1_access=conv1_access+1;\n")
    elif name == "C1W":
        original += (
            "      if (c1_weight_addr_o>=C1WD) $fatal(1,\"C1W OOB\");\n"
            "      c1_weight_data_i<=w1mem[c1_weight_addr_o];\n")
    else:
        original += (
            "      if (c2_weight_addr_o>=C2WD) $fatal(1,\"C2W OOB\");\n"
            "      c2_weight_data_i<=w2mem[c2_weight_addr_o];\n"
            "      conv2_access=conv2_access+1;\n")
    original += "    end"
    replacement = (
        "    for (integer lane=0; lane<4; lane=lane+1) begin\n"
        f"      if ({req}[lane]) begin\n"
        f"        if ({addr}[lane*{aw} +: {aw}] >= {total})\n"
        f'          $fatal(1,"{name} lane address OOB");\n'
        f"        {data}[lane*8 +: 8] <= {mem}[{addr}[lane*{aw} +: {aw}]];\n"
    )
    if counter:
        replacement += f"        {counter}={counter}+1;\n"
    replacement += "      end\n    end"
    tb = changed(tb, original, replacement)

baseline.TB = tb


def run_case(
    repo: Path, iverilog: Path, dims: tuple[int, int, int, int, int],
    seed: int, scenario: str, m1: int, m2: int,
) -> None:
    """Compile and run one PA2 developer smoke case with the selected Icarus tools."""
    iverilog = Path(shutil.which(str(iverilog)) or executable("iverilog"))
    with tempfile.TemporaryDirectory(prefix=f"pv_pa2_full_{scenario}_") as directory:
        tmp = Path(directory)
        baseline.make_case(tmp, dims, seed, scenario, m1, m2)
        if not (tmp / "tb.sv").read_text(encoding="ascii").lstrip().startswith("module tb;"):
            raise AssertionError("Generated testbench missing root module declaration")
        paths = [
            repo / "rtl/common/plantvision_mac_s8.sv",
            repo / "rtl/common/plantvision_relu_q24.sv",
            repo / "rtl/pa2/plantvision_conv4_pa2.sv",
            repo / "rtl/pa2/plantvision_conv1_pool_pa2.sv",
            repo / "rtl/pa2/plantvision_tiny_cnn_pa2.sv",
        ]
        exe = tmp / "sim.vvp"
        subprocess.run(
            [str(iverilog), "-g2012", "-Wall", "-s", "tb", "-o", str(exe),
             *(str(p) for p in paths), str(tmp / "tb.sv")],
            check=True, cwd=tmp,
        )
        vvp = iverilog.with_name("vvp.exe" if iverilog.suffix.lower() == ".exe" else "vvp")
        subprocess.run([str(vvp), str(exe)], check=True, cwd=tmp, timeout=210)


baseline.run_case = run_case

if __name__ == "__main__":
    raise SystemExit(baseline.main())
