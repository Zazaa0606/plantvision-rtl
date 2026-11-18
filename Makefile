# PlantVision RTL: reproducible simulation and synthesis entrypoints.
#
# make sim           - 4x4 AND 32x32 independent AI-authored SV testbench
# make sim-small     - fast 4x4 synthetic subset
# make sim-pa2-conv4 - independently written synthetic PA2 4-lane Conv TB
# make sim-pa2-pool  - independent 4-lane Conv1 streaming pool test
# make sim-pa2-full  - developer full 4-MAC CNN scalar/PyTorch regression
# make sim-pa2-independent - independently written full-CNN scalar reference
# make synth         - generic Yosys PA1 stats; NOT a SKY130 PPA result
# make synth-sky130  - requires verified SKY130_LIB typical-corner .lib
# make demo          - remains blocked until VGA Verilator C++ harness exists.
#
# In Windows GNU Make, use the available python.exe; Linux/WSL uses python3.
ifeq ($(OS),Windows_NT)
PYTHON ?= python
else
PYTHON ?= python3
endif

.PHONY: check sim sim-small sim-pa2-conv4 sim-pa2-pool sim-pa2-full sim-pa2-independent sim-vga synth synth-sky130 demo

check:
	$(PYTHON) sw/scripts/check_repo.py

sim:
	$(PYTHON) sw/scripts/run_rtl_sim.py --case both

sim-small:
	$(PYTHON) sw/scripts/run_rtl_sim.py --case small

sim-pa2-conv4:
	$(PYTHON) sw/scripts/run_pa2_conv4_independent.py

sim-pa2-pool:
	$(PYTHON) sw/scripts/run_pa2_conv1_pool_independent.py

sim-pa2-full:
	$(PYTHON) sw/scripts/pa2_full_cnn_smoke.py --full

sim-pa2-independent:
	$(PYTHON) sw/scripts/run_pa2_full_cnn_independent.py

sim-vga:
	$(PYTHON) sw/scripts/run_vga_smoke.py

synth:
	$(PYTHON) sw/scripts/run_synth.py --flow generic

synth-sky130:
	$(PYTHON) sw/scripts/run_synth.py --flow sky130

demo:
	@echo "NOT IMPLEMENTED: Verilator CNN + VGA C++ harness is not integrated" >&2
	@exit 2
