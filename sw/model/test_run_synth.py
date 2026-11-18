"""Pure tool-flow contract tests; no synthesis tool or model files required."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_synth import build_script, extract_summary


class YosysFlowContracts(unittest.TestCase):
    def test_generic_is_default_nominal_without_physical_mapping(self) -> None:
        script = build_script("/tmp/pv", "nominal", "generic", None)
        self.assertIn("synth -flatten -top plantvision_tiny_cnn_pa1 -noabc", script)
        self.assertIn("hierarchy -check -top plantvision_tiny_cnn_pa1", script)
        self.assertIn("ltp -noff", script)
        self.assertNotIn("dfflibmap", script)
        self.assertNotIn("abc -liberty", script)
        self.assertNotIn("chparam", script)

    def test_small_shape_is_explicit_and_non_nominal(self) -> None:
        script = build_script("/tmp/pv", "small", "generic", None)
        self.assertIn("chparam -set IMG_W 4 -set IMG_H 4", script)
        self.assertIn("-set C0 2 -set C1 2 -set C2 3", script)

    def test_sky130_needs_real_liberty(self) -> None:
        with self.assertRaisesRegex(ValueError, "SKY130_LIB"):
            build_script("/tmp/pv", "nominal", "sky130", None)
        script = build_script("/tmp/pv", "nominal", "sky130", "/tmp/sky130.lib")
        self.assertIn('dfflibmap -liberty "/tmp/sky130.lib"', script)
        self.assertIn('abc -liberty "/tmp/sky130.lib"', script)
        self.assertIn('stat -liberty "/tmp/sky130.lib"', script)

    def test_report_parses_last_yosys_stat_only(self) -> None:
        raw = """=== internal_module ===
   Number of cells:                2
     $_DFF_P_                      1

=== plantvision_tiny_cnn_pa1 ===
   Number of cells:                64
     $_DFF_P_                      8
     $_SDFFE_PN0P_                 4
     $_AND_                       52

Longest topological path in module plantvision_tiny_cnn_pa1:
  length=42
"""
        result = extract_summary(raw)
        self.assertEqual(result["generic_or_mapped_cell_total"], 64)
        self.assertEqual(result["flipflop_primitive_count"], 12)
        self.assertEqual(result["yosys_ltp_logic_depth"], 42)
        self.assertIsNone(result["liberty_area_if_mapped"])

if __name__ == "__main__":
    unittest.main()