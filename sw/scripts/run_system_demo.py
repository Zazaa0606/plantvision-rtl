"""Developer system demo. Synthetic by default; private trained fixtures optional.
No host CNN, no injected status or software overlay. Not acceptance or PPA.
"""
from pathlib import Path
import argparse, json, subprocess, shutil

ROOT=Path(__file__).resolve().parents[2]
RTL=["rtl/common/plantvision_mac_s8.sv","rtl/common/plantvision_relu_q24.sv",
     "rtl/common/plantvision_vga_640x480.sv","rtl/pa2/plantvision_conv4_pa2.sv",
     "rtl/pa2/plantvision_conv1_pool_pa2.sv","rtl/pa2/plantvision_tiny_cnn_pa2.sv",
     "rtl/pa2/plantvision_top.sv"]

def synthetic(root):
    # Same simple center-tap model, positive red channel passes through both
    # convolutions, FC = [64-x,x]. RGB fixtures differ only by input.
    """Generate two synthetic images and one shared model with known scores."""
    w1=[0]*108; w1[4]=1
    w2=[0]*288; w2[4]=1
    wf=[0]*16;wf[0]=-1;wf[8]=1
    for k,r in enumerate((-30,100)):
        folder=root/f"train_truth_{k}";folder.mkdir(parents=True,exist_ok=True)
        chw=[r]*1024+[i%32-16 for i in range(1024)]+[i//32-16 for i in range(1024)]
        for name,vals,bits in [
          ("train_sample_chw8",chw,8),("conv1_w8",w1,8),("conv1_b32",[0]*4,32),
          ("conv2_w8",w2,8),("conv2_b32",[0]*8,32),("fc_w8",wf,8),
          ("fc_b32",[64,0],32),("conv_q24_m32",[1<<24]*2,32)]:
            (folder/(name+".mem")).write_text("".join(f"{v&((1<<bits)-1):0{bits//4}x}\n" for v in vals),encoding="ascii")
        rgb=bytes(chw[c*1024+i]+128 for i in range(1024) for c in range(3))
        (folder/"source_rgb32.ppm").write_bytes(b"P6\n32 32\n255\n"+rgb)
    return [64,0,-36,100]

def main():
    """Build the Verilator system and run its synthetic or private fixture demo."""
    ap=argparse.ArgumentParser()
    ap.add_argument("--fixtures",type=Path)
    ap.add_argument("--output",type=Path,default=ROOT/"build/system_demo")
    ap.add_argument("--jobs",type=int,default=2)
    ap.add_argument("--variant",choices=("pa1","pa2"),default="pa2")
    args=ap.parse_args(); out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.fixtures:
        fixtures=args.fixtures.resolve()
        report=json.loads((fixtures/"report.json").read_text())
        cases=sorted(report["cases"],key=lambda c:c["truth_class"])
        assert [c["truth_class"] for c in cases]==[0,1]
        expected=[n for c in cases for n in c["scores"]]
    else:
        fixtures=out/"synthetic";expected=synthetic(fixtures)
    verilator=shutil.which("verilator")
    if not verilator: raise RuntimeError("Verilator required")
    obj=out/"obj"; exe=obj/"Vplantvision_top"
    lanes=1 if args.variant=="pa1" else 4
    sources=RTL if lanes==4 else [*RTL,"rtl/pa1/plantvision_conv_pa1.sv",
        "rtl/pa1/plantvision_conv1_pool_pa1.sv","rtl/pa1/plantvision_tiny_cnn_pa1.sv"]
    cmd=[verilator,"--cc","--exe","--build","--top-module","plantvision_top","--Mdir",str(obj),
         "-j",str(args.jobs),"-Wno-fatal",f"-GCNN_LANES={lanes}",
         "-CFLAGS",f"-std=c++17 -DPLANTVISION_CNN_LANES={lanes}",*[str(ROOT/p) for p in sources],
         str(ROOT/"sw/harness/plantvision_demo.cpp")]
    with (out/"compile.log").open("wb") as log:
        subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=360)
    print("SYSTEM_DEMO_BUILD_PASS",flush=True)
    p=subprocess.run([str(exe),str(fixtures),str(out/"frames"),*map(str,expected)],cwd=ROOT,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
    (out/"demo.log").write_bytes(p.stdout)
    print(p.stdout.decode(errors="replace"),end="",flush=True)
    p.check_returncode()
    assert b"SYSTEM_DEVELOPER_DEMO_PASS" in p.stdout
    return 0
if __name__=="__main__":raise SystemExit(main())
