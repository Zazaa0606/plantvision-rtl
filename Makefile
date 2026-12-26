# PlantVision RTL: reproducible simulation and synthesis entrypoints.
#
# make sim           - 4x4 AND 32x32 independent AI-authored SV testbench
# make sim-small     - fast 4x4 synthetic subset
# make sim-pa2-conv4 - independently written synthetic PA2 4-lane Conv TB
# make sim-pa2-pool  - independent 4-lane Conv1 streaming pool test
# make sim-pa2-full  - developer full 4-MAC CNN scalar/PyTorch regression
# make sim-pa2-independent - independently written full-CNN scalar reference
# make sim-ordered-mac - ordered INT32 cancellation in both PA1 and PA2
# make synth         - generic Yosys PA1 stats; NOT a SKY130 PPA result
# make synth-sky130  - requires verified SKY130_LIB typical-corner .lib
# make demo          - developer system smoke with Verilator C++ and synthetic ROMs
#
# In Windows GNU Make, use the available python.exe; Linux/WSL uses python3.
ifeq ($(OS),Windows_NT)
PYTHON ?= python
else
PYTHON ?= python3
endif

.PHONY: check sim sim-small sim-pa2-conv4 sim-pa2-pool sim-pa2-full sim-pa2-independent sim-ordered-mac synth synth-sky130 demo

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

ORDERED_MAC_SIM ?= icarus
sim-ordered-mac:
	$(PYTHON) sw/scripts/run_ordered_mac.py --simulator $(ORDERED_MAC_SIM)

synth:
	$(PYTHON) sw/scripts/run_synth.py --flow generic

synth-sky130:
	$(PYTHON) sw/scripts/run_synth.py --flow sky130

# Optional DEMO_FIXTURES points to private local trained ROMs + report.json.
# Synthetic fixtures are generated under ignored build by default.
DEMO_OUTPUT ?= build/system_demo
demo:
	$(PYTHON) sw/scripts/run_system_demo.py --output "$(DEMO_OUTPUT)" $(if $(DEMO_FIXTURES),--fixtures "$(DEMO_FIXTURES)",)
