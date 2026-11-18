# PA1 independent AI-authored SystemVerilog verification

This testbench was authored independently of the implementation author's
`pa1_full_cnn_smoke.py` and `pa1_train_rom_replay.py` testbench templates.
The RTL module is `rtl/pa1/plantvision_tiny_cnn_pa1.sv`, based on the candidate
numeric and synchronous ROM contract in `doc/spec/PlantVision_RTL_SPEC_v0.3.md`
and the RTL port documentation. This is an independent **AI reviewer test**;
it is **not** human acceptance, D0/D1/D2 signoff or a frozen model claim.

The testbench constructs small, entirely synthetic signed tensors in SV and
recomputes all stages with mathematical loops: SAME 3x3 convolution, signed
INT32 bias/MAC, nonnegative Q24 rounding and saturation, max pool 2x2,
Conv2, rounded GAP, signed FC and tie-breaking argmax. It checks the actual
Conv1 pre-ReLU outputs, pooled values, Conv2 pre-ReLU outputs, GAP words,
signed scores and class. All seven independent ROM ports are registered
one-cycle synchronous read models, with address bounds assertions.

Synthetic coverage includes signed weights/activations/biases, a Q24 half
multiplier, saturation to 127, score tie selecting class 0, busy START ignored,
input Q24 multiplier latched at START, invalid/negative Q24 abort, Conv1/Conv2
and FC arithmetic overflow aborts, one-cycle DONE and sticky results, reset
during processing and successful recovery. Each run has a watchdog.

From repository root with Icarus Verilog on PATH:

```sh
iverilog -g2012 -s tb_pa1_cnn_independent -o pa1_independent.vvp \
  tb/tb_pa1_cnn_independent.sv \
  rtl/pa1/plantvision_tiny_cnn_pa1.sv \
  rtl/pa1/plantvision_conv1_pool_pa1.sv \
  rtl/pa1/plantvision_conv_pa1.sv \
  rtl/common/plantvision_relu_q24.sv \
  rtl/common/plantvision_mac_s8.sv
vvp pa1_independent.vvp
```

Optional external TRAIN-only replay: first independently verify SHA256 of all
eight files in `provisional_replay_manifest.json` against its `rom_sha256`
mapping. Read `raw_integer_scores` and `predicted_class` from that manifest.
Compile with `-DTRAIN_ROM`, then run the resulting VVP with:

```sh
vvp pa1_independent_train.vvp +rom_dir=/outside/git/rom-folder \
  +expect0=MANIFEST_SCORE_0 +expect1=MANIFEST_SCORE_1 \
  +expect_class=MANIFEST_PREDICTED_CLASS
```

The ROM directory must contain the manifest-listed image/weight/bias/Q24
files, and the Q24 `.mem` is read as two signed 32-bit words. No real ROM,
sample data, model weight, or trained output is present in this repository.
The provenance of the provisional TRAIN-only vector does not demonstrate
generalization or access/approval for a sealed TEST split.

The test checks functional behavior only at this candidate PA1 contract.
It does not establish accuracy, PPA, VGA timing, PA2 equivalence, or final
team acceptance. The independent replay complements, but does not replace,
separate human review and reproducible integration testing.

### Full-size synthetic 32x32 regression (not TRAIN data)

The independently authored bench now supports a second synthetic shape with
`-DPA1_FULL_SIZE` (32x32, C0=3, C1=4, C2=8). The new GitHub workflow
compiles and executes both the 4x4 and 32x32 modes with the same independently
computed SAME convolution / Q24 / MaxPool / GAP / signed FC golden, including
explicit Q24 invalid input, reset, repeated START, tie and each overflow.

Locally verified Icarus full-size result: 9 scenarios, 28,754 checks,
1,703,297 registered ROM reads, 3,256,597 simulation cycles. This is synthetic
unit verification only, not actual hardware PPA or independent human
acceptance. The private TRAIN-derived ROM replay remains separate and requires
manual authorized provenance/hash verification; no real ROMs are put in CI.
