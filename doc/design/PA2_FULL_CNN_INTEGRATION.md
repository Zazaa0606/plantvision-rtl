# PA2 full TinyCNN integration — Draft implementation evidence

Scope: new candidate `rtl/pa2/plantvision_tiny_cnn_pa2.sv`, stacked on
Draft PR #17. This is **not** a claim of final D2 acceptance or SKY130 PPA.

## Integrated datapath

Signed INT8 32x32 RGB CHW → four-lane Conv1 SAME with ordered INT32 prefix
checks → ReLU/Q24 → row-streamed 2x2 MaxPool → four replicated pool feature
memories → four-lane Conv2 SAME with ordered prefix checks → ReLU/Q24 →
integer GAP → signed INT8 FC and argmax. The output/result interface and
numeric conventions are inherited from PA1.

- Conv1 and Conv2 each have four independent one-cycle registered external
  activation/weight read lanes and one registered bias port.
- The 16x16x4 nominal pool tensor is written identically to **four copies**
  on each finished 2x2 window. Conv2 reads one arbitrary CHW word per copy per
  cycle without cross-lane bank conflicts. Pool replay and the Conv2 phase
  execute in disjoint periods; no physical SRAM inference is assumed.
- External input image/Conv1 weights/Conv2 weights remain four-read-port
  interfaces; a real physical implementation must provide ROM replication,
  another proven architecture, or an equivalent macro. This candidate does
  **not** include physical memory instances.
- Four copies of the nominal 1,024-byte pool RAM imply 4,096 bytes of pooled
  storage before implementation overhead. Input ROM 3,072 bytes and weight
  ROMs 108 and 288 bytes each would also need replication if implemented
  using single-read-port memories.

## Executable checks

- `python -B sw/scripts/run_pa2_conv1_pool_independent.py`: independent
  synthetic Conv1→pool check against scalar OIHW/CHW/Q24 golden, using 4x4
  and 32x32, including reset, invalid multiplier, positive/negative prefix
  overflow, backpressure, and four simultaneous pool-read requests.
- `python sw/scripts/pa2_full_cnn_smoke.py --full`: **developer** testbench
  for entire Conv1/Pool/Conv2/GAP/FC pipeline, reusing seeded PA1 synthetic
  fixture and scalar/PyTorch integer golden. Exercises 14 scenarios including
  two 32x32 end-to-end classifier runs, reset, repeat, tie, errors and overflow.
- `python -B sw/scripts/run_pa2_full_cnn_independent.py`: a separately
  authored synthetic full-CNN scalar oracle with explicit per-lane ROM
  address/protocol checks and layer outputs. Runs 4x4 and 32x32, including
  directed overflow/invalid Q24, reset, FC class/tie and 32x32 FC checks.
- `python -m unittest discover -s sw/model -p 'test_*.py' -q` and
  `python sw/scripts/check_repo.py` provide baseline Python/repository checks.

## Open acceptance blockers

1. Independent HUMAN signoff and physical same-ROM PA1/PA2 comparison.
   Developer smoke and AI-authored independent scalar TB are synthetic;
   they are neither trained nor held-out accuracy evidence.
2. Four-read-port ROM physical replication, SRAM/macro mapping and actual
   memory cost; generic array synthesis is not a physical memory plan.
3. Clock-constrained mapped SKY130 STA for ordered four-prefix adder path
   against 50 MHz, and matched-boundary PA1/PA2 mapped area/power.
4. VGA RTL and Verilator integration; independent human D0/D1/D2 signoff.

No PlantVillage/PlantDoc/Nông Lâm raw data or private trained ROMs are
included in this branch.
