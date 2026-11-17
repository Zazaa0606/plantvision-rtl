"""Developer smoke: full PA1 Conv1/Pool -> Conv2/GAP -> FC/Argmax.

Uses only seeded synthetic signed INT8 inputs and weights in temporary ROMs.
Cross-checks independently calculated scalar CNN integer math with the
existing integer_predict() Torch golden, then executes real Icarus RTL.
No PlantVillage, PlantDoc, Nông Lâm data or trained weights are accessed.
This is NOT a separately authored acceptance testbench or ASIC PPA.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import subprocess
import tempfile
import sys

import torch

from conv1_pool_smoke import calculate_golden, word
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from int8_reference import (
    QuantizedConv, QuantizedFC, QuantizedTinyCNN, integer_predict,
)


def synthetic_network(
    dims: tuple[int, int, int, int, int], seed: int, scenario: str,
    mul1: int, mul2: int,
) -> tuple[dict[str, list[int]], tuple[int, int, int] | None]:
    """Generate deterministic ROMs and Python/Torch expected score or abort."""
    width, height, ci, c1, c2 = dims
    rng = random.Random(seed)
    arr = {
        "img": [rng.randint(-128, 127) for _ in range(width * height * ci)],
        "c1w": [rng.randint(-127, 127) for _ in range(c1 * ci * 9)],
        "c1b": [rng.randint(-500, 500) for _ in range(c1)],
        "c2w": [rng.randint(-127, 127) for _ in range(c2 * c1 * 9)],
        "c2b": [rng.randint(-500, 500) for _ in range(c2)],
        "fcw": [rng.randint(-127, 127) for _ in range(c2 * 2)],
        "fcb": [rng.randint(-500, 500) for _ in range(2)],
    }
    if scenario in ("conv1_overflow", "conv2_overflow", "fc_overflow", "tie", "class1"):
        arr["img"] = [127] * len(arr["img"])
        arr["c1w"] = [127] * len(arr["c1w"])
        arr["c1b"] = [0] * c1
        arr["c2w"] = [127] * len(arr["c2w"])
        arr["c2b"] = [0] * c2
    if scenario == "conv1_overflow":
        arr["c1b"] = [(1 << 31) - 1] * c1
    elif scenario == "conv2_overflow":
        arr["c2b"] = [(1 << 31) - 1] * c2
    elif scenario == "fc_overflow":
        arr["fcw"] = [127] * (c2 * 2)
        arr["fcb"] = [(1 << 31) - 1] * 2
    elif scenario == "tie":
        arr["fcw"] = [0] * (c2 * 2)
        arr["fcb"] = [0, 0]
    elif scenario == "class1":
        arr["fcw"] = [0] * (c2 * 2)
        arr["fcb"] = [-100, 100]

    if scenario.startswith("invalid_") or scenario.endswith("_overflow"):
        return arr, None

    # Independent scalar OIHW/CHW implementation, not RTL.
    _, pool1 = calculate_golden(
        arr["img"], arr["c1w"], arr["c1b"], (width, height, ci, c1), mul1
    )
    c2_feature, _ = calculate_golden(
        pool1, arr["c2w"], arr["c2b"],
        (width // 2, height // 2, c1, c2), mul2,
    )
    area = (width // 2) * (height // 2)
    gap = [
        (sum(c2_feature[ch * area : (ch + 1) * area]) + area // 2) // area
        for ch in range(c2)
    ]
    scores = [
        arr["fcb"][cl] + sum(
            gap[k] * arr["fcw"][cl * c2 + k] for k in range(c2)
        )
        for cl in range(2)
    ]
    if any(not -(1 << 31) <= s < (1 << 31) for s in scores):
        raise OverflowError("Unexpected classifier overflow")
    expected = (scores[0], scores[1], int(scores[1] > scores[0]))

    torch.set_num_threads(1)
    net = QuantizedTinyCNN(
        conv1=QuantizedConv(
            torch.tensor(arr["c1w"], dtype=torch.int64).reshape(c1, ci, 3, 3),
            torch.tensor(arr["c1b"], dtype=torch.int64), mul1, 1.0,
        ),
        conv2=QuantizedConv(
            torch.tensor(arr["c2w"], dtype=torch.int64).reshape(c2, c1, 3, 3),
            torch.tensor(arr["c2b"], dtype=torch.int64), mul2, 1.0,
        ),
        fc=QuantizedFC(
            torch.tensor(arr["fcw"], dtype=torch.int64).reshape(2, c2),
            torch.tensor(arr["fcb"], dtype=torch.int64), 1.0,
        ),
    )
    norm = torch.tensor(arr["img"], dtype=torch.float32).reshape(
        1, ci, height, width
    ) / 128.0
    cls, torch_scores = integer_predict(net, norm)
    direct = tuple(torch_scores.flatten().tolist()) + (int(cls[0].item()),)
    if direct != expected:
        raise AssertionError(
            f"scalar-vs-existing-Torch disagreement: {expected} != {direct}"
        )
    return arr, expected


TB = r"""
module tb;
  localparam integer IW=__IW__, IH=__IH__, C0=__C0__, C1=__C1__, C2=__C2__;
  localparam integer AD=IW*IH*C0, C1WD=C1*C0*9, C2WD=C2*C1*9, FCWD=2*C2;
  localparam integer AA=(AD<2)?1:$clog2(AD), A1=(C1WD<2)?1:$clog2(C1WD);
  localparam integer A2=(C2WD<2)?1:$clog2(C2WD), AF=(FCWD<2)?1:$clog2(FCWD);
  localparam integer B1=(C1<2)?1:$clog2(C1), B2=(C2<2)?1:$clog2(C2);
  reg clk_50=0,rst_n=0,start_i=0;
  reg signed [31:0] conv1_q24_i=32'h__M1__, conv2_q24_i=32'h__M2__;
  wire busy_o,done_o,error_o,result_valid_o,class_id_o;
  wire signed [31:0] score0_o,score1_o;
  wire img_req_o,c1_weight_req_o,c1_bias_req_o;
  wire c2_weight_req_o,c2_bias_req_o,fc_weight_req_o,fc_bias_req_o;
  wire [AA-1:0] img_addr_o;
  wire [A1-1:0] c1_weight_addr_o;
  wire [B1-1:0] c1_bias_addr_o;
  wire [A2-1:0] c2_weight_addr_o;
  wire [B2-1:0] c2_bias_addr_o;
  wire [AF-1:0] fc_weight_addr_o;
  wire fc_bias_addr_o;
  reg signed [7:0] img_data_i=0,c1_weight_data_i=0;
  reg signed [7:0] c2_weight_data_i=0,fc_weight_data_i=0;
  reg signed [31:0] c1_bias_data_i=0,c2_bias_data_i=0,fc_bias_data_i=0;
  reg signed [7:0] imgmem [0:AD-1], w1mem [0:C1WD-1],
                   w2mem [0:C2WD-1],wfcmem [0:FCWD-1];
  reg signed [31:0] b1mem [0:C1-1],b2mem [0:C2-1],bfcmem [0:1];
  integer cycles=0,ignored_starts=0,conv1_access=0,conv2_access=0,fc_access=0;

  always #5 clk_50=~clk_50;
  plantvision_tiny_cnn_pa1 #(
    .IMG_W(IW),.IMG_H(IH),.C0(C0),.C1(C1),.C2(C2)
  ) dut (
    .clk_50(clk_50),.rst_n(rst_n),.start_i(start_i),
    .conv1_q24_i(conv1_q24_i),.conv2_q24_i(conv2_q24_i),
    .busy_o(busy_o),.done_o(done_o),.error_o(error_o),
    .result_valid_o(result_valid_o),.class_id_o(class_id_o),
    .score0_o(score0_o),.score1_o(score1_o),
    .img_req_o(img_req_o),.img_addr_o(img_addr_o),.img_data_i(img_data_i),
    .c1_weight_req_o(c1_weight_req_o),.c1_weight_addr_o(c1_weight_addr_o),
    .c1_weight_data_i(c1_weight_data_i),
    .c1_bias_req_o(c1_bias_req_o),.c1_bias_addr_o(c1_bias_addr_o),
    .c1_bias_data_i(c1_bias_data_i),
    .c2_weight_req_o(c2_weight_req_o),.c2_weight_addr_o(c2_weight_addr_o),
    .c2_weight_data_i(c2_weight_data_i),
    .c2_bias_req_o(c2_bias_req_o),.c2_bias_addr_o(c2_bias_addr_o),
    .c2_bias_data_i(c2_bias_data_i),
    .fc_weight_req_o(fc_weight_req_o),.fc_weight_addr_o(fc_weight_addr_o),
    .fc_weight_data_i(fc_weight_data_i),
    .fc_bias_req_o(fc_bias_req_o),.fc_bias_addr_o(fc_bias_addr_o),
    .fc_bias_data_i(fc_bias_data_i)
  );

  always @(posedge clk_50) begin
    if (img_req_o) begin
      if (img_addr_o>=AD) $fatal(1,"IMG OOB");
      img_data_i<=imgmem[img_addr_o];conv1_access=conv1_access+1;
    end
    if (c1_weight_req_o) begin
      if (c1_weight_addr_o>=C1WD) $fatal(1,"C1W OOB");
      c1_weight_data_i<=w1mem[c1_weight_addr_o];
    end
    if (c1_bias_req_o) begin
      if (c1_bias_addr_o>=C1) $fatal(1,"C1B OOB");
      c1_bias_data_i<=b1mem[c1_bias_addr_o];
    end
    if (c2_weight_req_o) begin
      if (c2_weight_addr_o>=C2WD) $fatal(1,"C2W OOB");
      c2_weight_data_i<=w2mem[c2_weight_addr_o];
      conv2_access=conv2_access+1;
    end
    if (c2_bias_req_o) begin
      if (c2_bias_addr_o>=C2) $fatal(1,"C2B OOB");
      c2_bias_data_i<=b2mem[c2_bias_addr_o];
    end
    if (fc_weight_req_o) begin
      if (fc_weight_addr_o>=FCWD) $fatal(1,"FCW OOB");
      fc_weight_data_i<=wfcmem[fc_weight_addr_o];
      fc_access=fc_access+1;
    end
    if (fc_bias_req_o) fc_bias_data_i<=bfcmem[fc_bias_addr_o];
    if (rst_n) begin
      cycles=cycles+1;
      if (cycles > __LIMIT__) $fatal(1,"TIMED OUT cycles=%0d state=%0d conv1busy=%b conv1done=%b conv1_complete=%b conv2busy=%b conv2done=%b fc_idx=%0d",cycles,dut.state,dut.conv1_busy,dut.conv1_done,dut.conv1_complete,dut.conv2_busy,dut.conv2_done,dut.fc_idx);
    end
  end

  always @(negedge clk_50) begin
    if (busy_o && rst_n) begin
      start_i = ((cycles%131)==0);
      if (start_i) ignored_starts=ignored_starts+1;
      conv1_q24_i = 32'sh7fffffff; // Confirm multiplier snapshot.
      conv2_q24_i = 32'sh7fffffff;

    end
  end

  initial begin
    $readmemh("img.mem",imgmem);$readmemh("c1w.mem",w1mem);
    $readmemh("c1b.mem",b1mem);$readmemh("c2w.mem",w2mem);
    $readmemh("c2b.mem",b2mem);$readmemh("fcw.mem",wfcmem);
    $readmemh("fcb.mem",bfcmem);
    repeat (3) @(negedge clk_50);
    rst_n=1;start_i=1;
    @(negedge clk_50);start_i=0;
    __RESET_BODY__
    wait(done_o);
    #1;
    if (error_o !== 1'b__ERROR__)
      $fatal(1,"ERROR status mismatch");
    if (result_valid_o !== 1'b__VALID__)
      $fatal(1,"RESULT_VALID mismatch");
    if (__VALID__ == 1) begin
      if (score0_o !== 32'sh__SCORE0__ ||
          score1_o !== 32'sh__SCORE1__ ||
          class_id_o !== 1'b__CLASS__)
        $fatal(1,"CLASS MISMATCH got scores=%0d,%0d class=%0d; want %0d,%0d,%0d",
               score0_o,score1_o,class_id_o,32'sh__SCORE0__,32'sh__SCORE1__,__CLASS__);
      repeat (4) begin
        @(posedge clk_50);#1;
        if (!result_valid_o || done_o || busy_o ||
            score0_o !== 32'sh__SCORE0__ ||
            score1_o !== 32'sh__SCORE1__)
           $fatal(1,"RESULT hold contract failure");
      end
      if (conv1_access==0 || conv2_access==0 || fc_access!=2*C2)
        $fatal(1,"Incomplete ROM operations %0d,%0d,%0d",
               conv1_access,conv2_access,fc_access);
      __REPEAT_BODY__
    end
    $display("FULL_CNN_PASS case=__NAME__ class=%0d scores=%0d,%0d cycles=%0d",
             class_id_o,score0_o,score1_o,cycles);
    $finish;
  end
endmodule
"""


def make_case(
    folder: Path, dims: tuple[int, int, int, int, int], seed: int,
    scenario: str, m1: int, m2: int,
) -> None:
    """Write only temporary synthetic ROMs and a scenario-specific SV testbench."""
    arr, expected = synthetic_network(dims, seed, scenario, m1, m2)
    roms = [
        ("img", 8), ("c1w", 8), ("c1b", 32),
        ("c2w", 8), ("c2b", 32), ("fcw", 8), ("fcb", 32),
    ]
    for name, bits in roms:
        (folder / f"{name}.mem").write_text(
            "\n".join(word(x, bits) for x in arr[name])+"\n", encoding="ascii"
        )
    w,h,ci,c1,c2 = dims
    valid = int(expected is not None)
    reset_body = ""
    if scenario == "reset":
        reset_body = r"""
    repeat (31) @(negedge clk_50);
    rst_n=0;start_i=0;
    @(posedge clk_50);#1;
    if (busy_o || done_o || error_o || result_valid_o)
      $fatal(1,"RESET did not clear all control flags");
    @(negedge clk_50);
    rst_n=1;start_i=1;
    conv1_q24_i=32'h__M1__;
    conv2_q24_i=32'h__M2__;
    @(negedge clk_50);start_i=0;
"""
    reset_body = reset_body.replace("__M1__", f"{m1 & 0xffffffff:08x}").replace("__M2__", f"{m2 & 0xffffffff:08x}")
    repeat_body = ""
    if scenario == "repeat":
        repeat_body = r"""
      @(negedge clk_50);
      conv1_q24_i=32'h__M1__;conv2_q24_i=32'h__M2__;
      start_i=1;
      @(negedge clk_50);start_i=0;
      wait(done_o);#1;
      if (busy_o || error_o || !result_valid_o ||
          score0_o !== 32'h__SCORE0__ ||
          score1_o !== 32'h__SCORE1__ ||
          class_id_o !== 1'b__CLASS__)
        $fatal(1,"Second START without reset does not match first inference");
      $display("REPEATED_START_PASS");
"""
        for token, value in {
            "__M1__":f"{m1 & 0xffffffff:08x}",
            "__M2__":f"{m2 & 0xffffffff:08x}",
            "__SCORE0__":f"{expected[0] & 0xffffffff:08x}",
            "__SCORE1__":f"{expected[1] & 0xffffffff:08x}",
            "__CLASS__":str(expected[2]),
        }.items():
            repeat_body=repeat_body.replace(token, value)
    replacements = {
        "__IW__":str(w), "__IH__":str(h), "__C0__":str(ci),
        "__C1__":str(c1), "__C2__":str(c2),
        "__M1__":f"{m1 & 0xffffffff:08x}",
        "__M2__":f"{m2 & 0xffffffff:08x}",
        "__ERROR__":"0" if valid else "1", "__VALID__":str(valid),
        "__SCORE0__":f"{expected[0] & 0xffffffff:08x}" if expected else "00000000",
        "__SCORE1__":f"{expected[1] & 0xffffffff:08x}" if expected else "00000000",
        "__CLASS__":str(expected[2]) if expected else "0",
        "__NAME__":scenario,
        "__LIMIT__":str(max(1000,15*(
            w*h*c1*ci*9 + (w//2)*(h//2)*c2*c1*9 + 1000
        ))),
        "__RESET_BODY__": reset_body, "__REPEAT_BODY__": repeat_body,
    }
    sv=TB
    for old,new in replacements.items():
        sv=sv.replace(old,new)
    if "__" in sv:
        raise AssertionError("Unreplaced template tokens")
    (folder/"tb.sv").write_text(sv, encoding="ascii")


def run_case(
    repo: Path, iverilog: Path, dims: tuple[int,int,int,int,int],
    seed:int, scenario:str, m1:int, m2:int,
) -> None:
    """Run one externally checked Icarus simulation with strict timeout."""
    with tempfile.TemporaryDirectory(prefix=f"pv_full_{scenario}_") as folder:
        tmp=Path(folder)
        make_case(tmp,dims,seed,scenario,m1,m2)
        paths=[
            repo/"rtl/common/plantvision_mac_s8.sv",
            repo/"rtl/common/plantvision_relu_q24.sv",
            repo/"rtl/pa1/plantvision_conv_pa1.sv",
            repo/"rtl/pa1/plantvision_conv1_pool_pa1.sv",
            repo/"rtl/pa1/plantvision_tiny_cnn_pa1.sv",
        ]
        exe=tmp/"sim.vvp"
        subprocess.run([str(iverilog),"-g2012","-Wall","-s","tb","-o",str(exe),
                        *(str(p) for p in paths),str(tmp/"tb.sv")],
                       check=True,cwd=tmp)
        vvp=iverilog.with_name("vvp.exe" if iverilog.suffix.lower()==".exe" else "vvp")
        subprocess.run([str(vvp),str(exe)],check=True,cwd=tmp)


def main()->int:
    """Verify full synthetic models and error-handling scenarios against RTL."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--iverilog",type=Path,default=Path("iverilog"))
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    models=[
        ((4,4,1,1,1),9206,14487,1001,"normal"),
        ((4,4,3,4,8),9206,14487,1002,"normal"),
        ((8,8,3,2,3),1<<24,1<<24,1003,"normal"),
        ((4,4,1,1,1),1<<24,1<<24,1004,"tie"),
        ((4,4,1,1,1),1<<24,1<<24,1005,"class1"),
        ((4,4,3,4,8),9206,14487,1006,"reset"),
        ((4,4,3,4,8),9206,14487,1014,"repeat"),
        ((4,4,1,1,1),1<<24,1<<24,1007,"conv1_overflow"),
        ((4,4,1,1,1),1<<24,1<<24,1008,"conv2_overflow"),
        ((4,4,1,1,1),1<<24,1<<24,1009,"fc_overflow"),
        ((4,4,1,1,1),0,1<<24,1010,"invalid_conv1"),
        ((4,4,1,1,1),1<<24,0,1011,"invalid_conv2"),
    ]
    if args.full:
        models.extend([
            ((32,32,3,4,8),9206,14487,1012,"normal"),
            ((32,32,3,4,8),9206,14487,1013,"normal"),
        ])
    for dims,m1,m2,seed,scenario in models:
        run_case(args.repo.resolve(),args.iverilog,dims,seed,scenario,m1,m2)
    print(f"FULL_CNN_DEVELOPER_SMOKE_PASS models={len(models)}")
    return 0


if __name__=="__main__":
    raise SystemExit(main())