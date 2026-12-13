# System demo experiment (developer checkpoint, 2026-12-13)

The candidate CNN is e22f47e. This isolated branch integrates the renderer
experiment b1ac5c3 (based on PR19 55c0de7); it does not change either teammate's
branch or claim independent acceptance. The 50 MHz SKY130 evidence is for the
CNN core only, not for this expanded system.

## Interface
* plantvision_top: single synchronous 50 MHz clock, 4-bit sample_id_i,
  start_i and existing CNN ROM/Q24 ports. SAMPLE_COUNT is 1..16 (default 2).
  The demo harness is limited to the two fixed nominal 32x32 RGB samples.
* An accepted valid START latches cnn_sample_id_o; the immutable external
  sample bank uses this ID for all CHW ROM responses. START while busy is
  ignored. Invalid ID completes with error, no CNN START and no ROM access;
  the rejected result masks old scores/class. Reset clears status and IDs.
* VGA latches display_sample_id_o and display_sample_valid_o at the raster
  wrap, on the same edge as the renderer state. External combinational RGB444
  lookup uses that ID. Invalid/empty display is black in the image region.
  External data is immutable during a run: these IDs are not an on-chip
  copy of image memory. There is no physical SRAM or latency pipeline here.
* The renderer preserves one full PROCESSING frame for the tested short
  isolated jobs, then shows HEALTHY/DISEASED. Multiple jobs between display
  updates may coalesce to the most recent accepted job. The demo waits for a
  completed result frame before starting another sample. The display may lag
  the inference by up to two frame boundaries for a short isolated job.
* display_state_o is a diagnostic read-only output: 0 READY, 1 PROCESSING,
  2 HEALTHY, 3 DISEASED, 4 ERROR. C++ captures pins, never injects a class
  or draws an overlay. Physical memory subsystem is not implemented. The E3 UI follow-up below adds INPUT and sample-ID text. Display image and state do not change mid-frame.

## Run
Linux/WSL with Python 3, Verilator (tested 5.020), GNU make and C++17 compiler:
```sh
make demo
make demo DEMO_FIXTURES=/private/local/two_cases DEMO_OUTPUT=/private/output
```
Default generates two deterministic synthetic samples under ignored build,
with one common center-tap model and analytically expected scores 64,0 and
-36,100. No PyTorch or dataset needed. The optional private fixture directory
has report.json and train_truth_0/1 containing the existing 8 ROM files and
source_rgb32.ppm; both samples must use identical model ROMs. Expected scores
are used only in developer assertions. No private trained model committed.

## Developer evidence
Both make demo runs (synthetic and provisional trained) PASS. In each run,
11 complete frames were checked across sequential sample selection, invalid
ID, reset during inference and successful recovery. True START-to-DONE
count is 114749 cycles inclusive; earlier smoke 114753 includes four extra
result-hold cycles. Trained scores are 1318,-31 and -312,1255. Each frame
has 307200 visible pixels, 102400 image pixel checks, HSYNC 50400 and VSYNC
1600 low pixel ticks. Sample ID/valid/display state are stable over every
captured frame. The two result PPMs exactly match earlier Icarus result
captures, and recovered sample0 PPM matches original sample0.
Existing independent acceptance tests are unchanged. Old VGA standalone
smoke expecting midframe state changes is intentionally not imported into
this experimental branch. Developer checks do not replace Long's review.
Group must approve D0/D1, model and final I/O contract, update independent
test coverage for combined system, and review CI before merge.

## Width-bounded VGA arithmetic follow-up
The 32-bit inferred division/modulo operations in the initial renderer were
replaced by exact bounded unsigned arithmetic: image offsets 9-bit (0..319),
label horizontal offset 8-bit (0..149), vertical offset 4-bit (0..13), glyph
bit index 6-bit (0..34 for valid coordinates). All three trained result PPMs
(including reset recovery) are byte-identical to the pre-change captures.
The same final executable also passes the synthetic 11-frame smoke.

Yosys 0.33 generic synth -flatten -noabc, check -assert, stat and ltp -noff:
whole system 52839 -> 34642 cells, longest topological path 924 -> 168;
VGA alone 19982 -> 1776 cells, path 927 -> 168. These are generic cell counts
and structural path lengths, NOT mapped SKY130 area or timing. External
image/weight ROMs are excluded. The 50 MHz prelayout STA result applies only
to the earlier CNN core, not the full system. make check, make sim (PA1
existing suite), make synth (PA1 generic: 38781 cells, 8795 FF, depth 73)
and make demo passed on this integration experiment. PA1/CNN sources did
not change in the VGA width follow-up. Independent review is still required.


## E3 UI follow-up
Added INPUT header and footer IDLE/BUSY/DONE/ERR with two decimal sample-ID digits, or -- if invalid. All text is RTL glyph lookup; IDs arrive from the already latched display snapshot. Legacy wrapper ties the new metadata inputs invalid. Coordinate decode is separated from glyph lookup after initial five-frame Icarus run timed out at 180s.
Rerun standalone developer probe: five full frames READY/PROCESSING/HEALTHY/DISEASED/ERROR, 26250 glyph-region pixels and 512000 image pixels checked, zero mismatches, includes IDs 00,15 and invalid. Top-level Icarus elaboration PASS. Existing CNN source unchanged. The previous 47923d1 system demo and generic synthesis evidence does not automatically apply to this UI revision. Final combined Verilator demo and system mapped STA must be rerun after E: / WSL is stable. No new acceptance TB in repository, no independent approval.
