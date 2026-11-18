# PA2 four-lane convolution: memory and timing acceptance gate (Draft)

Scope: `rtl/pa2/plantvision_conv4_pa2.sv` at initial candidate HEAD `997d0e0`. This is an implementation decision log, **not** physical signoff, an SRAM macro specification, or a measured Fmax.

## Interface requirements observed

- Four independent registered 8-bit activation read ports, each with request/address, and four independent registered 8-bit weight read ports. One bias read port is also registered. Data are consumed one cycle after address/request sampling.
- Each output uses four consecutive OIHW taps per group. The last group can have inactive lanes; padding suppresses only activation reads, not in-range weight reads.
- Four products are accumulated in tap order. Every intermediate signed 33-bit prefix is range-checked against INT32, with a combinational chain before the accumulator flip-flop.
- Output valid/address/value must remain stable while `out_ready_i=0`; restart/reset behavior must continue to match the independently tested RTL.

## Physical memory alternatives to evaluate

| Architecture | Four concurrent reads? | Primary constraint |
| --- | --- | --- |
| Four replicated 1-read-port ROMs for weights | Yes, for read-only weights | 4x copy of stored bits and distribution/routing; exact cost unmeasured |
| Four replicated 1-read-port activation memories | Yes, if every write is broadcast to all copies | 4x storage and write consistency; full CNN update scheme unimplemented |
| Four banks by channel/tap/address | Conditional | Need collision-free proof for every SAME-padding address and four-lane group; contiguous OIHW taps do not guarantee conflict-free activation addresses |
| Time-multiplexed single/two-port memory | Not at one group per scheduled read cycle | Additional cycles and a revised request/data handshake; must remeasure same-stimulus throughput |
| Real multi-read-port macro | Only if such macro actually exists in the chosen flow | Approved corner, compiler/macros, timing and area evidence required |

**Current decision:** keep the four-read-port contract as a candidate interface; do not assert that an ordinary single-port SRAM satisfies it, or treat generic RTL synthesis as mapped storage cost. The first implementation to benchmark should state the exact banking/replication policy and account for *all* activation, weight, pooled and control storage in both PA1/PA2.

## Required reproducible evidence before PPA acceptance

1. Hold identical 32x32 input, INT8/Q24 values, weights, model topology, output/stall policy, clock and explicit memory latency across PA1 and PA2. Verify Conv1, MaxPool, Conv2, GAP, FC/Argmax bit-exact end-to-end against independent Python golden.
2. Add focused negative-prefix overflow, trailing partial-lane group, and 32x32 address/boundary tests. Distinguish independent TB assertions from designer smoke tests.
3. Report per-cycle activation/weight port transactions, bank allocation and any collisions; show that the chosen memory schedule can return the expected lane data without changing arithmetic order.
4. Synthesize the **same complete module boundary** for PA1 and PA2 with an approved mapped SKY130 typical Liberty/macro model. Record tool versions, logs, mapped cell area, FFs, memory macro/replica area, constraints and reproducible scripts.
5. Run constrained STA including the serial 33-bit prefix path, memory arrival/setup times, fanout and a 50 MHz target (20 ns period, subject to actual constraints). Record worst slack and path, not only `ltp -noff` depth. Obtain separately justified switching-power estimates if requested.
6. Run complete CNN same-stimulus cycle measurements and VGA integration; do not substitute 4x4 kernel cycle speedups for full-system throughput.

## Current evidence and limitations

- PR #17 initial GitHub CI `pa2-conv4-independent`, run `44260271562`: 4x4 synthetic Icarus checks passed. Generic isolated Conv4 Yosys reported **4,600 cells** and `ltp -noff` **110**. This excludes external memories, complete CNN, SKY130 mapped timing/area and VGA.
- Guardian review on initial HEAD found no reproducible P1/P2 kernel functional defect, but identified these memory/STA integration requirements as blockers. No D2 signoff is asserted.
