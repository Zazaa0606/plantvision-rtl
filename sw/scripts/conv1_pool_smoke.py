"""Synthetic, reproducible bit-exact Conv1→ReLU/Q24→MaxPool developer smoke.

This generates private temporary ROMs and compares the integrated RTL against
an independent scalar Python integer convolution/requantization/pooling oracle.
It does NOT access PlantVillage/PlantDoc data or trained checkpoints. These
tests are written by the implementer, not independent acceptance coverage.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import subprocess
import tempfile


def word(value: int, bits: int) -> str:
    """Return a fixed-width two's-complement memory word without 0x prefix."""
    if not -(1 << (bits - 1)) <= value < (1 << (bits - 1)):
        raise ValueError(f"Value outside signed {bits} bits")
    return f"{value & ((1 << bits) - 1):0{bits // 4}x}"


def quantize(acc: int, multiplier: int) -> int:
    """Apply integer Q24 round-half-away followed by unsigned ReLU saturation."""
    if not 0 < multiplier < (1 << 31):
        raise ValueError("Invalid multiplier")
    return min(127, (max(0, acc) * multiplier + (1 << 23)) >> 24)


def calculate_golden(
    image: list[int],
    weights: list[int],
    biases: list[int],
    dimensions: tuple[int, int, int, int],
    multiplier: int,
) -> tuple[list[int], list[int]]:
    """Calculate reference Conv1 feature and 2x2 pooled CHW tensors in integers."""
    width, height, inputs, outputs = dimensions
    full: list[int] = []
    for oc in range(outputs):
        for y in range(height):
            for x in range(width):
                acc = biases[oc]
                for ic in range(inputs):
                    for ky in range(3):
                        for kx in range(3):
                            iy, ix = y + ky - 1, x + kx - 1
                            value = image[(ic * height + iy) * width + ix] if 0 <= iy < height and 0 <= ix < width else 0
                            coefficient = weights[((oc * inputs + ic) * 3 + ky) * 3 + kx]
                            acc += value * coefficient
                if not -(1 << 31) <= acc < (1 << 31):
                    raise OverflowError("Golden convolution overflow")
                full.append(quantize(acc, multiplier))
    pooled: list[int] = []
    for oc in range(outputs):
        for y in range(height // 2):
            for x in range(width // 2):
                positions = [
                    full[(oc * height + 2 * y + dy) * width + 2 * x + dx]
                    for dy in range(2) for dx in range(2)
                ]
                pooled.append(max(positions))
    return full, pooled


def generate_case(
    directory: Path,
    dimensions: tuple[int, int, int, int],
    multiplier: int,
    seed: int,
    scenario: str = "normal",
) -> int:
    """Write synthetic memory, expected pool results and a self-checking SV bench.

    Returns:
        Number of expected pooled output words, or zero on expected abort.
    """
    w, h, cin, cout = dimensions
    rng = random.Random(seed)
    x = [rng.randint(-128, 127) for _ in range(w * h * cin)]
    coeff = [rng.randint(-127, 127) for _ in range(cout * cin * 9)]
    bias = [rng.randint(-1000, 1000) for _ in range(cout)]
    if scenario == "overflow":
        x = [127] * len(x)
        coeff = [127] * len(coeff)
        bias = [(1 << 31) - 20] * len(bias)
    expected = []
    if scenario not in ("overflow", "invalid"):
        _, expected = calculate_golden(x, coeff, bias, dimensions, multiplier)
    files = (
        ("activation.mem", x, 8),
        ("weight.mem", coeff, 8),
        ("bias.mem", bias, 32),
        ("pooled_expected.mem", expected or [0], 8),
    )
    for name, values, bits in files:
        (directory / name).write_text("\n".join(word(v, bits) for v in values) + "\n", encoding="ascii")

    template = r"""
module tb;
  localparam integer IW=__IW__, IH=__IH__, IC=__IC__, OC=__OC__;
  localparam integer AD=IW*IH*IC, WD=OC*IC*9, BD=OC;
  localparam integer PD=OC*(IH/2)*(IW/2);
  localparam integer AA=(AD<2)?1:$clog2(AD);
  localparam integer WA=(WD<2)?1:$clog2(WD);
  localparam integer BA=(BD<2)?1:$clog2(BD);
  localparam integer PA=(PD<2)?1:$clog2(PD);
  reg clk_50=0,rst_n=0,start_i=0;
  reg signed [31:0] multiplier_i=32'sh__MULT__;
  wire busy_o,done_o,error_o,pooled_complete_o;
  wire act_req_o, weight_req_o, bias_req_o, pool_valid_o;
  wire [AA-1:0] act_addr_o;
  wire [WA-1:0] weight_addr_o;
  wire [BA-1:0] bias_addr_o;
  wire [PA-1:0] pool_addr_o;
  wire signed [7:0] pool_data_o,pool_read_data_o;
  reg pool_ready_i=0,pool_read_req_i=0;
  reg [PA-1:0] pool_read_addr_i=0;
  reg signed [7:0] act_data_i=0,weight_data_i=0;
  reg signed [31:0] bias_data_i=0;
  reg signed [7:0] amem [0:AD-1],wmem [0:WD-1],expected [0:PD-1];
  reg signed [31:0] bmem [0:BD-1];
  integer ticks=0,seen=0,stalls=0,act_reads=0,zero_taps=0;
  reg holding=0;
  reg [PA-1:0] held_address=0;
  reg signed [7:0] held_word=0;
  integer index;

  always #5 clk_50=~clk_50;
  plantvision_conv1_pool_pa1 #(
    .IN_W(IW),.IN_H(IH),.IN_C(IC),.OUT_C(OC)
  ) dut(
    .clk_50(clk_50),.rst_n(rst_n),.start_i(start_i),.multiplier_i(multiplier_i),
    .busy_o(busy_o),.done_o(done_o),.error_o(error_o),
    .pooled_complete_o(pooled_complete_o),
    .act_req_o(act_req_o),.act_addr_o(act_addr_o),.act_data_i(act_data_i),
    .weight_req_o(weight_req_o),.weight_addr_o(weight_addr_o),.weight_data_i(weight_data_i),
    .bias_req_o(bias_req_o),.bias_addr_o(bias_addr_o),.bias_data_i(bias_data_i),
    .pool_valid_o(pool_valid_o),.pool_ready_i(pool_ready_i),
    .pool_addr_o(pool_addr_o),.pool_data_o(pool_data_o),
    .pool_read_req_i(pool_read_req_i),.pool_read_addr_i(pool_read_addr_i),
    .pool_read_data_o(pool_read_data_o)
  );

  always @(posedge clk_50) begin
    if (act_req_o) begin
      if (act_addr_o >= AD) $fatal(1,"ACT OOB");
      act_data_i <= amem[act_addr_o];
      act_reads = act_reads+1;
    end
    if (weight_req_o) begin
      if (weight_addr_o >= WD) $fatal(1,"WGT OOB");
      weight_data_i <= wmem[weight_addr_o];
      if (!act_req_o) zero_taps=zero_taps+1;
    end
    if (bias_req_o) begin
      if (bias_addr_o >= BD) $fatal(1,"BIAS OOB");
      bias_data_i <= bmem[bias_addr_o];
    end
    if (rst_n) begin
      ticks = ticks+1;
      if (ticks > __TIMEOUT__) $fatal(1,"TIMEOUT tick=%0d",ticks);
      if (holding && (!pool_valid_o || pool_addr_o !== held_address ||
                      pool_data_o !== held_word))
        $fatal(1,"Pool output changed under stall");
      holding = pool_valid_o && !pool_ready_i;
      if (holding) begin
        held_word=pool_data_o;
        held_address=pool_addr_o;
        stalls=stalls+1;
      end
      if (pool_valid_o && pool_ready_i) begin
        if (pool_addr_o !== seen) $fatal(1,"POOL ADDR got %0d expected %0d",pool_addr_o,seen);
        if (pool_data_o !== expected[seen])
          $fatal(1,"POOL DATA addr %0d RTL=%0d PY=%0d",seen,pool_data_o,expected[seen]);
        seen=seen+1;
      end
    end
  end

  always @(negedge clk_50) begin
    if (rst_n && busy_o) begin
      pool_ready_i = (seen==0 && stalls<4) ? 1'b0 : ((ticks%17)>4);
      start_i = ((ticks%59)==0); // Must not restart while BUSY.
      // The coefficient is latched at the original START.
      multiplier_i = 32'sh__NOISE_MULT__;
    end
  end

  initial begin
    $readmemh("activation.mem",amem);
    $readmemh("weight.mem",wmem);
    $readmemh("bias.mem",bmem);
    $readmemh("pooled_expected.mem",expected);
    repeat (3) @(negedge clk_50);
    rst_n=1;
    start_i=1;
    @(negedge clk_50); start_i=0;
    __RESET_SNIPPET__
    wait(done_o);
    #1;
    if (error_o !== 1'b__ERROR__) $fatal(1,"Error flag wrong");
    if (pooled_complete_o !== 1'b__COMPLETE__) $fatal(1,"Completion flag wrong");
    if (seen !== __EXPECTED__) $fatal(1,"Output count seen=%0d",seen);
    if (__ERROR__ == 0 && zero_taps==0) $fatal(1,"No padding observed");
    if (__ERROR__ == 0 && stalls<4) $fatal(1,"No backpressure observed");
    if (__ERROR__ == 0) begin
      // Confirm external one-cycle SRAM interface after complete.
      for (index=0;index<PD;index=index+1) begin
        @(negedge clk_50);
        pool_read_req_i=1;
        pool_read_addr_i=index;
        @(posedge clk_50); #1;
        if (pool_read_data_o !== expected[index])
          $fatal(1,"RAM READBACK addr %0d RTL=%0d PY=%0d",index,pool_read_data_o,expected[index]);
      end
      @(negedge clk_50);pool_read_req_i=0;
    end
    $display("CONV1_POOL_PASS case=__NAME__ outputs=%0d stalls=%0d padded=%0d cycles=%0d",
      seen,stalls,zero_taps,ticks);
    $finish;
  end
endmodule
"""
    reset_snippet = ""
    if scenario == "reset":
        reset_snippet = r"""
    repeat (90) @(negedge clk_50);
    rst_n=0; start_i=0;
    @(posedge clk_50); #1;
    if (busy_o || done_o || error_o || pooled_complete_o || pool_valid_o)
      $fatal(1,"Reset did not clear controller");
    @(negedge clk_50); rst_n=1; start_i=1; multiplier_i=32'sh__MULT__;
    seen=0; stalls=0; holding=0;
    @(negedge clk_50); start_i=0;
"""
    reset_snippet = reset_snippet.replace("__MULT__", f"{multiplier & 0xffffffff:08x}")
    replacements = {
        "__IW__": str(w), "__IH__": str(h), "__IC__": str(cin), "__OC__": str(cout),
        "__MULT__": f"{multiplier & 0xffffffff:08x}",
        "__NOISE_MULT__": "7fffffff" if multiplier != (1 << 31)-1 else "00000001",
        "__TIMEOUT__": str(max(500, 15 * w*h*cout*cin*9)),
        "__ERROR__": "1" if scenario in ("overflow", "invalid") else "0",
        "__COMPLETE__": "0" if scenario in ("overflow", "invalid") else "1",
        "__EXPECTED__": str(len(expected)),
        "__RESET_SNIPPET__": reset_snippet,
        "__NAME__": scenario,
    }
    if scenario == "invalid":
        replacements["__MULT__"] = "ffffffff"
        replacements["__NOISE_MULT__"] = "00000001"
    for old, new in replacements.items():
        template = template.replace(old,new)
    (directory / "tb_generated.sv").write_text(template, encoding="ascii")
    return len(expected)


def run_case(repo: Path, compiler: Path, dim: tuple[int,int,int,int], scale: int, seed: int, scenario: str) -> None:
    """Run a single Icarus DUT using temporary synthetic memories."""
    with tempfile.TemporaryDirectory(prefix=f"plantvision_conv1_pool_{scenario}_") as path:
        folder=Path(path)
        generate_case(folder,dim,scale,seed,scenario)
        exe=folder/"test.vvp"
        rtl=[
            repo/"rtl/common/plantvision_mac_s8.sv",
            repo/"rtl/common/plantvision_relu_q24.sv",
            repo/"rtl/pa1/plantvision_conv_pa1.sv",
            repo/"rtl/pa1/plantvision_conv1_pool_pa1.sv",
        ]
        subprocess.run([str(compiler), "-g2012","-Wall","-s","tb","-o",str(exe),
                        *(str(f) for f in rtl),str(folder/"tb_generated.sv")],
                       cwd=folder,check=True)
        vvp=compiler.with_name("vvp.exe" if compiler.suffix.lower()==".exe" else "vvp")
        subprocess.run([str(vvp),str(exe)],cwd=folder,check=True)


def test_requant_unit(repo: Path, compiler: Path) -> None:
    """Cross-check directed/reproducible Q24 integer corner cases separately."""
    vectors = [
        (-2147483648, 1),(-1,1),(0,1),(1,1),(1,1<<23),(1,1<<24),
        (2,1<<22),(3,1<<23),(254,1<<23),(255,1<<23),(256,1<<23),
        (2147483647,1),(2147483647,(1<<31)-1),
        (1,9206),(1000,9206),(200000,9206),
    ]
    rnd=random.Random(20261117)
    vectors += [(rnd.randint(-2147483648,2147483647),
                 rnd.randint(1,2147483647)) for _ in range(80)]
    vectors.extend([(1000,0),(1000,-1)])
    lines=[
        "module tb;",
        "reg signed [31:0] acc=0,multiplier=0;",
        "wire [7:0] q;",
        "wire invalid;",
        "plantvision_relu_q24 dut(.acc_i(acc),.multiplier_i(multiplier),.q_o(q),.invalid_multiplier_o(invalid));",
        "initial begin",
    ]
    for idx,(acc,mult) in enumerate(vectors):
        invalid=int(mult<=0)
        golden=quantize(acc,mult) if mult>0 else 0
        lines.append(
            f"acc=32'h{acc&0xffffffff:08x}; multiplier=32'h{mult&0xffffffff:08x};"
            f" #1; if(q!==8'd{golden} || invalid!==1'b{invalid})"
            f" $fatal(1,\"Q24 vector {idx} mismatch acc=%0d coef=%0d q=%0d\",acc,multiplier,q);"
        )
    lines += [f'$display("Q24_INTEGER_PASS vectors={len(vectors)}");','$finish;','end','endmodule']
    with tempfile.TemporaryDirectory(prefix="plantvision_q24_") as folder:
        target=Path(folder)
        tb=target/"q24_tb.sv"
        tb.write_text("\n".join(lines)+"\n",encoding="ascii")
        out=target/"q24.vvp"
        subprocess.run([str(compiler),"-g2012","-s","tb","-o",str(out),
                        str(repo/"rtl/common/plantvision_relu_q24.sv"),str(tb)],
                       cwd=target,check=True)
        vvp=compiler.with_name("vvp.exe" if compiler.suffix.lower()==".exe" else "vvp")
        subprocess.run([str(vvp),str(out)],cwd=target,check=True)


def main() -> int:
    """Run all candidate Conv1 postprocess comparisons with synthetic vectors."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--iverilog",type=Path,default=Path("iverilog"))
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    repo=args.repo.resolve()
    test_requant_unit(repo,args.iverilog)
    scenarios=[
        ((4,4,3,2),9206,101,"normal"),
        ((2,2,1,1),1<<24,102,"normal"),
        ((6,4,1,3),1<<23,103,"normal"),
        ((4,4,3,2),1,104,"normal"),
        ((4,4,1,2),(1<<31)-1,105,"normal"),
        ((4,4,3,2),9206,106,"reset"),
        ((2,2,1,1),1<<24,107,"overflow"),
        ((2,2,1,1),1<<24,108,"invalid"),
    ]
    if args.full:
        scenarios += [
            ((32,32,3,4),9206,109,"normal"),
            ((16,16,4,8),14487,110,"normal"),
        ]
    for dims,mul,seed,scenario in scenarios:
        run_case(repo,args.iverilog,dims,mul,seed,scenario)
    print(f"CONV1_POOL_DEVELOPER_SMOKE_PASS scenarios={len(scenarios)}")
    return 0


if __name__=="__main__":
    raise SystemExit(main())