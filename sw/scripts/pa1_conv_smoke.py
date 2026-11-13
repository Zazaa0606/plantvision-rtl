"""Developer-only, reproducible PA1 convolution RTL/Python smoke comparison.

Generates synthetic CHW activation/weight/bias .mem files in a temporary
directory, calculates an independent scalar SAME-padding convolution in
Python, then runs Icarus Verilog on RTL from the checkout.

This is NOT an independently authored acceptance testbench and does NOT
prove complete CNN inference, INT8 Q24 requantization or final PPA.
No PlantVillage/PlantDoc datasets or model weights are touched.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import subprocess
import tempfile


def signed_hex(value: int, width: int) -> str:
    """Encode a signed integer as fixed-width two's-complement hexadecimal."""
    assert -(1 << (width - 1)) <= value < (1 << (width - 1))
    return f"{value & ((1 << width) - 1):0{width // 4}x}"


def create_case(
    folder: Path,
    case: str,
    width: int,
    height: int,
    input_channels: int,
    output_channels: int,
    seed: int,
    overflow: bool = False,
) -> None:
    """Write deterministic, entirely synthetic ROM and expected output vectors."""
    rng = random.Random(seed)
    a = [rng.randint(-128, 127) for _ in range(width * height * input_channels)]
    w = [rng.randint(-127, 127) for _ in range(output_channels * input_channels * 9)]
    bias = [rng.randint(-200, 200) for _ in range(output_channels)]
    if overflow:
        a = [127] * len(a)
        w = [127] * len(w)
        bias = [2**31 - 8] * len(bias)

    expected: list[int] = []
    for oc in range(output_channels):
        for y in range(height):
            for x in range(width):
                total = bias[oc]
                for ic in range(input_channels):
                    for ky in range(3):
                        for kx in range(3):
                            iy, ix = y + ky - 1, x + kx - 1
                            if 0 <= iy < height and 0 <= ix < width:
                                av = a[(ic * height + iy) * width + ix]
                            else:
                                av = 0
                            wv = w[((oc * input_channels + ic) * 3 + ky) * 3 + kx]
                            total += av * wv
                if not overflow:
                    if not -(1 << 31) <= total < (1 << 31):
                        raise OverflowError("Unexpected sample accumulator overflow")
                    expected.append(total)

    for filename, values, bits in (
        ("activation.mem", a, 8),
        ("weight.mem", w, 8),
        ("bias.mem", bias, 32),
        ("expected.mem", expected if not overflow else [0] * (width * height * output_channels), 32),
    ):
        (folder / filename).write_text(
            "\n".join(signed_hex(v, bits) for v in values) + "\n",
            encoding="ascii",
        )

    testbench = r"""
module tb;
  localparam integer IW=__IW__, IH=__IH__, IC=__IC__, OC=__OC__;
  localparam integer AD=IW*IH*IC, WD=OC*IC*9, BD=OC, OD=IW*IH*OC;
  localparam integer AA=(AD<=1)?1:$clog2(AD);
  localparam integer WA=(WD<=1)?1:$clog2(WD);
  localparam integer BA=(BD<=1)?1:$clog2(BD);
  localparam integer OA=(OD<=1)?1:$clog2(OD);
  reg clk_50=0,rst_n=0,start_i=0,out_ready_i=0;
  wire busy_o,done_o,error_o,act_req_o,weight_req_o,bias_req_o,out_valid_o;
  wire [AA-1:0] act_addr_o;
  wire [WA-1:0] weight_addr_o;
  wire [BA-1:0] bias_addr_o;
  wire [OA-1:0] out_addr_o;
  wire signed [31:0] out_acc_o;
  reg signed [7:0] act_data_i=0,weight_data_i=0;
  reg signed [31:0] bias_data_i=0;
  reg signed [7:0] amem [0:AD-1], wmem [0:WD-1];
  reg signed [31:0] bmem [0:BD-1], expected [0:OD-1];
  integer seen=0, ticks=0, stalled=0, requests=0, padded=0;
  reg hold_expected=0;
  reg [OA-1:0] held_addr=0;
  reg signed [31:0] held_acc=0;

  always #5 clk_50=~clk_50;
  plantvision_conv_pa1 #(.IN_W(IW),.IN_H(IH),.IN_C(IC),.OUT_C(OC)) dut (
    .clk_50(clk_50),.rst_n(rst_n),.start_i(start_i),.busy_o(busy_o),
    .done_o(done_o),.error_o(error_o),
    .act_req_o(act_req_o),.act_addr_o(act_addr_o),.act_data_i(act_data_i),
    .weight_req_o(weight_req_o),.weight_addr_o(weight_addr_o),.weight_data_i(weight_data_i),
    .bias_req_o(bias_req_o),.bias_addr_o(bias_addr_o),.bias_data_i(bias_data_i),
    .out_valid_o(out_valid_o),.out_ready_i(out_ready_i),
    .out_addr_o(out_addr_o),.out_acc_o(out_acc_o)
  );

  always @(posedge clk_50) begin
    if (act_req_o) begin
      if (act_addr_o >= AD) $fatal(1,"Activation address OOB");
      act_data_i <= amem[act_addr_o];
      requests = requests + 1;
    end
    if (weight_req_o) begin
      if (weight_addr_o >= WD) $fatal(1,"Weight address OOB");
      weight_data_i <= wmem[weight_addr_o];
      if (!act_req_o) padded = padded + 1;
    end
    if (bias_req_o) begin
      if (bias_addr_o >= BD) $fatal(1,"Bias address OOB");
      bias_data_i <= bmem[bias_addr_o];
    end
    if (rst_n) begin
      ticks = ticks+1;
      if (ticks > __TIMEOUT__) $fatal(1,"Simulation timed out");
      if (hold_expected && (!out_valid_o || out_addr_o !== held_addr ||
                            out_acc_o !== held_acc))
        $fatal(1,"Output changed under backpressure");
      hold_expected = out_valid_o && !out_ready_i;
      if (hold_expected) begin held_addr=out_addr_o; held_acc=out_acc_o; end
      if (out_valid_o && !out_ready_i) stalled=stalled+1;
      if (out_valid_o && out_ready_i) begin
        if (out_addr_o !== seen) $fatal(1,"Output address %0d expected %0d",out_addr_o,seen);
        if (out_acc_o !== expected[seen])
          $fatal(1,"Output %0d RTL=%0d Python=%0d",seen,out_acc_o,expected[seen]);
        seen=seen+1;
      end
    end
  end

  always @(negedge clk_50) begin
    if (rst_n && busy_o) begin
      out_ready_i = (seen==0 && stalled<3) ? 1'b0 : ((ticks%13)>3);
      start_i = ((ticks%47)==0); // Must be ignored while BUSY.
    end
  end

  initial begin
    $readmemh("activation.mem",amem);
    $readmemh("weight.mem",wmem);
    $readmemh("bias.mem",bmem);
    $readmemh("expected.mem",expected);
    repeat (3) @(negedge clk_50);
    rst_n=1;
    start_i=1;
    @(negedge clk_50);
    start_i=0;
    wait(done_o);
    #1;
    if (error_o !== 1'b__ERROR__) $fatal(1,"Error output mismatch");
    if (seen !== __EXPECTED__) $fatal(1,"Missing outputs, seen=%0d",seen);
    if (__ERROR__ == 0 && padded == 0) $fatal(1,"Padding never tested");
    if (__ERROR__ == 0 && stalled == 0) $fatal(1,"Output backpressure never tested");
    $display("PA1_SMOKE_PASS case=__CASE__ outputs=%0d act_requests=%0d padded_taps=%0d stalls=%0d ticks=%0d",
      seen,requests,padded,stalled,ticks);
    $finish;
  end
endmodule
""";
    for old, new in (
        ("__IW__", str(width)), ("__IH__", str(height)),
        ("__IC__", str(input_channels)), ("__OC__", str(output_channels)),
        ("__TIMEOUT__", str(max(300, 8 * width * height * output_channels * input_channels * 9))),
        ("__ERROR__", "1" if overflow else "0"),
        ("__EXPECTED__", "0" if overflow else str(len(expected))),
        ("__CASE__", case),
    ):
        testbench = testbench.replace(old, new)
    (folder / "tb_generated.sv").write_text(testbench, encoding="ascii")


def run_case(repo: Path, iverilog: Path, size: tuple[int, int, int, int], seed: int, overflow: bool, reset_midway: bool = False) -> None:
    """Compile and verify RTL outputs against independent scalar convolution."""
    name = "reset_recovery" if reset_midway else ("overflow" if overflow else "x".join(str(x) for x in size))
    with tempfile.TemporaryDirectory(prefix=f"plantvision_pa1_{name}_") as location:
        temp = Path(location)
        create_case(temp, name, *size, seed, overflow=overflow)
        if reset_midway:
            tbpath = temp / "tb_generated.sv"
            bench = tbpath.read_text(encoding="ascii")
            old = "    wait(done_o);\n    #1;\n"
            new = '''    wait(out_valid_o);
    @(negedge clk_50); rst_n=0; start_i=0;
    @(posedge clk_50); #1;
    if (busy_o || done_o || error_o || out_valid_o)
      $fatal(1,"Reset did not clear controller");
    @(negedge clk_50); rst_n=1; start_i=1; seen=0; stalled=0;
    @(negedge clk_50); start_i=0;
    wait(done_o);
    #1;
'''
            if old not in bench:
                raise AssertionError("Missing done handshake for reset case")
            tbpath.write_text(bench.replace(old, new, 1), encoding="ascii")
        executable = temp / "sim.vvp"
        cmd = [
            str(iverilog), "-g2012", "-Wall", "-s", "tb", "-o",
            str(executable),
            str(repo / "rtl" / "common" / "plantvision_mac_s8.sv"),
            str(repo / "rtl" / "pa1" / "plantvision_conv_pa1.sv"),
            str(temp / "tb_generated.sv"),
        ]
        subprocess.run(cmd, check=True, cwd=temp)
        vvp = iverilog.with_name("vvp.exe" if iverilog.suffix.lower() == ".exe" else "vvp")
        subprocess.run([str(vvp), str(executable)], cwd=temp, check=True)


def main() -> int:
    """Run fixed-seed synthetic PA1 smoke scenarios and fail on discrepancies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--iverilog", type=Path, default=Path("iverilog"))
    parser.add_argument("--full", action="store_true", help="Include Conv1/Conv2 geometry")
    args = parser.parse_args()
    cases = [
        ((4, 3, 2, 2), 2026, False),
        ((1, 1, 1, 1), 2027, False),
        ((4, 4, 1, 2), 2028, False),
        ((1, 1, 1, 1), 2029, True),
        ((4, 3, 2, 2), 2032, False, True),
    ]
    if args.full:
        cases += [
            ((32, 32, 3, 4), 2030, False),
            ((16, 16, 4, 8), 2031, False),
        ]
    for case in cases:
        size, seed, overflow = case[:3]
        reset_midway = bool(case[3]) if len(case) == 4 else False
        run_case(args.repo.resolve(), args.iverilog, size, seed, overflow, reset_midway)
    print(f"PA1_DEVELOPER_SMOKE_PASS cases={len(cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
