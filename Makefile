.PHONY: check sim synth demo

check:
	python3 sw/scripts/check_repo.py

sim:
	@echo "NOT IMPLEMENTED: Verilator/Icarus RTL testbench missing" >&2
	@exit 2

synth:
	@echo "NOT IMPLEMENTED: Yosys SKY130 flows missing" >&2
	@exit 2

demo:
	@echo "NOT IMPLEMENTED: Verilator CNN + VGA C++ harness missing" >&2
	@exit 2
