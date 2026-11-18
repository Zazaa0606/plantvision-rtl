# PlantVision PA2 — VGA hardware renderer candidate (Draft)

This branch stacks on the PA2 dual-4-MAC CNN integration. It introduces an
RTL 640x480 25-MHz VGA raster, a 32x32 input image enlarged 10x, a status
panel and 5x7 glyph labels **READY**, **RUNNING**, **ERROR**, **HEALTHY** and
**DISEASED**. The classifier status/result pins come directly from the
actual `plantvision_tiny_cnn_pa2` module in
`plantvision_pa2_vga_top.sv`; the C++ harness never computes CNN results.

## Timings and interfaces

- Input clock: 50 MHz; pixel strobe generated every two clock edges, nominal
  25 MHz. Raster is 640 active +16 front porch +96 active-low HSYNC +48 back
  porch = **800 clocks/line**; 480 active +10 front porch +2 active-low
  VSYNC +33 back porch = **525 lines/frame**.
- Nominal 25 MHz / (800*525) = **59.52 frames/s**. This is a standard
  640x480-compatible candidate timing, not a validated physical monitor DAC.
- RTL outputs 4-bit R/G/B plus HSYNC/VSYNC and a pixel tick.
- The 32x32 display RGB source is a **separate external combinational lookup**
  via image_x/image_y and image_rgb. The caller must supply a pixel matching
  the **same selected image** as the signed CNN CHW ROM and maintain coherence.
  A real synchronous SRAM/BRAM display source needs an address prefetch
  pipeline and physical memory arbitration/replication; neither is solved
  by this candidate.
- The Verilator C++ program only feeds the external 32x32 RGB source from
  a P6 PPM input and captures the RGB/HSYNC/VSYNC pins into a 640x480 PPM.
  It does not draw status boxes, glyphs, classification, or image scaling.

## Local reproducible evidence

- `python sw/scripts/run_vga_smoke.py` (or `make sim-vga`):
  one complete raster frame in Icarus, 420,000 pixel ticks,
  307,200 visible pixels, 50,400 HSYNC-low ticks, 1,600 VSYNC-low ticks.
  Checks status color and source coordinate mapping. Also elaborates
  `plantvision_pa2_vga_top` with both Conv4 modules and VGA wired together.
- WSL Verilator 5.020 build of `plantvision_vga_640x480.sv` plus
  `sw/harness/vga_capture.cpp`, then capture from a synthetic 32x32 PPM:
  `VGA_VERILATOR_CAPTURE_PASS pixels=307200 hsync_low=50400 vsync_low=1600`.
  The raw 640x480 PPM is generated as an ignored local artifact, not committed.

## Acceptance limitations

This is **not yet a complete self-contained CNN + VGA demo** on physical
memory: the image-display port is combinational, external ROM contents are
not instantiated, and the capture harness exercises VGA with externally
selected status rather than executing the full CNN during capture. The
structural wrapper connects CNN status to VGA in actual synthesizable RTL,
but its end-to-end visual frame/score correspondence needs an independent
test with the same image/ROMs, then mapped memory/clock/STA and human review.
Do not mark D2, SKY130 PPA or hardware-VGA acceptance.
