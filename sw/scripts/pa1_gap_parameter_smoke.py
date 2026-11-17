"""Parameterized GAP-width safety smoke for PA1 TinyCNN.

This is an author-created synthetic hardware parameter test, not independent
acceptance. It checks the mathematically sized accumulator and hard-fails on
unsupported shapes rather than silently truncating GAP sums/rounding.
No dataset, image, model checkpoint, or trained weights are used.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import tempfile


def run_case(repo: Path, iverilog: str, width: int, height: int,
             c0: int, c1: int, c2: int, should_pass: bool) -> None:
    """Elaborate actual CNN RTL and check GAP top sum near the maximum."""
    area = width * height // 4
    maximum = 127 * area + area // 2
    required_bits = maximum.bit_length()
    before = 127 * (area - 1)
    final = 127 * area

    tb = r"""
module tb;
    plantvision_tiny_cnn_pa1 #(
        .IMG_W(__W__), .IMG_H(__H__), .C0(__C0__), .C1(__C1__), .C2(__C2__)
    ) dut ();
    initial begin
      #1;
      if ($bits(dut.gap_sum) !== __BITS__)
        $fatal(1,"GAP width got %0d want __BITS__", $bits(dut.gap_sum));
      dut.gap_sum = __PRE__;
      force dut.c2_q = 8'd127;
      #1;
      if (dut.gap_sum_next !== __FINAL__ ||
          dut.gap_rounded !== __MAX__ ||
          dut.gap_rounded / dut.GAP_SIZE !== 127)
        $fatal(1,"GAP arithmetic edge mismatch");
      $display("GAP_PARAM_PASS dims=__W__x__H__ c2=__C2__ bits=__BITS__ max=__MAX__");
      $finish;
    end
endmodule
"""
    for name, value in {
        "__W__": width, "__H__": height,
        "__C0__": c0, "__C1__": c1, "__C2__": c2,
        "__BITS__": required_bits,
        "__PRE__": before,
        "__FINAL__": final,
        "__MAX__": maximum,
    }.items():
        tb = tb.replace(name, str(value))

    with tempfile.TemporaryDirectory(prefix="pv_gap_param_") as dirname:
        directory = Path(dirname)
        testbench = directory / "tb.sv"
        executable = directory / "tb.vvp"
        testbench.write_text(tb, encoding="ascii")
        modules = [
            repo / "rtl/common/plantvision_mac_s8.sv",
            repo / "rtl/common/plantvision_relu_q24.sv",
            repo / "rtl/pa1/plantvision_conv_pa1.sv",
            repo / "rtl/pa1/plantvision_conv1_pool_pa1.sv",
            repo / "rtl/pa1/plantvision_tiny_cnn_pa1.sv",
        ]
        comp = subprocess.run(
            [iverilog, "-g2012", "-s", "tb", "-o", str(executable),
             *map(str, modules), str(testbench)],
            cwd=directory, capture_output=True, text=True,
        )
        if comp.returncode:
            raise AssertionError("RTL elaboration failed:\n" + comp.stdout + comp.stderr)
        runner = Path(iverilog).with_name(
            "vvp.exe" if Path(iverilog).suffix.lower() == ".exe" else "vvp"
        )
        sim = subprocess.run(
            [str(runner), str(executable)],
            cwd=directory, capture_output=True, text=True,
        )
        output = sim.stdout + sim.stderr
        if should_pass:
            if sim.returncode != 0 or "GAP_PARAM_PASS" not in output:
                raise AssertionError("Valid parameter GAP edge failed:\n" + output)
            print(output.strip().splitlines()[0])
        elif sim.returncode == 0 or "Unsupported PA1 CNN dimensions/channels" not in output:
            raise AssertionError(
                "Unsupported parameter did not fail closed:\n" + output
            )
        else:
            print(f"GAP_PARAM_REJECT_PASS dims={width}x{height} channels={c0},{c1},{c2}")


def main() -> int:
    """Validate the supported domain and explicit rejection at its edges."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--iverilog", default="iverilog")
    opts = parser.parse_args()
    for case in (
        (2, 2, 1, 1, 1, True),        # minimum spatial shape, GAP_SIZE=1, 7 bits
        (32, 32, 3, 4, 8, True),     # nominal 256-pixel GAP
        (128, 128, 1, 1, 1, True),   # maximum spatial dimension, GAP=4096
        (130, 2, 1, 1, 1, False),    # too wide
        (2, 130, 1, 1, 1, False),    # too tall
        (3, 4, 1, 1, 1, False),      # odd width invalid for 2x2 maxpool
        (4, 4, 1, 33, 1, False),     # channel bound exceeded
    ):
        run_case(opts.repo.resolve(), opts.iverilog, *case)
    print("GAP_PARAMETER_GUARD_PASS cases=7")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
