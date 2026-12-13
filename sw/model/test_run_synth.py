"""Pure tool-flow contract tests; no synthesis tool or model files required."""

from __future__ import annotations

from pathlib import Path
import hashlib
import math
import tempfile
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_synth import (build_script, extract_summary, inspect_sky130_liberty,
                       validate_mapped_statistics)


class YosysFlowContracts(unittest.TestCase):
    """Exercise generic and mapped synthesis command and report contracts."""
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


    def test_mapped_stat_with_cells_but_missing_area_is_rejected(self) -> None:
        """Guardian P2 regression: Yosys cell count alone must NEVER mean mapped PASS."""
        mapped_no_area = """=== plantvision_tiny_cnn_pa1 ===
   Number of cells:                  12
     sky130_fd_sc_hd__nand2_1        10
     sky130_fd_sc_hd__dfxtp_1         2

Longest topological path in module plantvision_tiny_cnn_pa1:
  length=7
"""
        stats = extract_summary(mapped_no_area)
        self.assertEqual(stats["generic_or_mapped_cell_total"], 12)
        self.assertEqual(stats["cell_breakdown"]["sky130_fd_sc_hd__nand2_1"], 10)
        self.assertIsNone(stats["liberty_area_if_mapped"])
        with self.assertRaisesRegex(RuntimeError, "positive top-level chip area"):
            validate_mapped_statistics(
                stats, {"sky130_fd_sc_hd__nand2_1", "sky130_fd_sc_hd__dfxtp_1"}
            )

    def test_mapped_stat_requires_all_cells_from_actual_liberty(self) -> None:
        """A positive area does not make an unmapped FF/logic cell valid."""
        raw = """=== plantvision_tiny_cnn_pa1 ===
   Number of cells:                  3
     sky130_fd_sc_hd__nand2_1         2
     $_DFF_P_                         1
   Chip area for module \\plantvision_tiny_cnn_pa1: 15.875
"""
        stats = extract_summary(raw)
        self.assertEqual(stats["liberty_area_if_mapped"], 15.875)
        with self.assertRaisesRegex(RuntimeError, "unmapped/non-Liberty"):
            validate_mapped_statistics(stats, {"sky130_fd_sc_hd__nand2_1"})

    def test_mapped_stat_accepts_positive_area_and_all_known_cells(self) -> None:
        """A complete, consistent mapped stat is eligible for a reported area."""
        raw = """=== plantvision_tiny_cnn_pa1 ===
   Number of cells:                  3
     sky130_fd_sc_hd__nand2_1         2
     sky130_fd_sc_hd__dfxtp_1         1
   Chip area for module '\\plantvision_tiny_cnn_pa1': 12.5

Longest topological path in module plantvision_tiny_cnn_pa1:
  length=9
"""
        stats = extract_summary(raw)
        self.assertEqual(
            validate_mapped_statistics(
                stats, {"sky130_fd_sc_hd__nand2_1", "sky130_fd_sc_hd__dfxtp_1"}
            ),
            12.5,
        )

    def test_mapped_stat_rejects_invalid_area_and_partial_cell_totals(self) -> None:
        """0/negative/NaN/inf area and missing breakdown are never usable."""
        valid = {
            "generic_or_mapped_cell_total": 4,
            "cell_breakdown": {"sky130_fd_sc_hd__and2_1": 4},
            "liberty_area_if_mapped": 5.5,
        }
        lib = {"sky130_fd_sc_hd__and2_1"}
        for invalid in (None, 0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(area=invalid):
                stats = dict(valid, liberty_area_if_mapped=invalid)
                with self.assertRaisesRegex(RuntimeError, "finite positive"):
                    validate_mapped_statistics(stats, lib)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            validate_mapped_statistics(
                dict(valid, cell_breakdown={"sky130_fd_sc_hd__and2_1": 3}), lib
            )

    def test_liberty_sha_identity_and_cell_catalog(self) -> None:
        """Mapped reports must be traceable to a specific typical-corner Liberty."""
        source = """library(sky130_fd_sc_hd__tt_025C_1v80) {
          cell(sky130_fd_sc_hd__nand2_1) { area : 5.25; }
          cell(sky130_fd_sc_hd__dfxtp_1) { area : 17.5; }
        }"""
        with tempfile.TemporaryDirectory() as path:
            lib = Path(path) / "sky130_fd_sc_hd__tt_025C_1v80.lib"
            lib.write_text(source, encoding="utf-8")
            metadata, names = inspect_sky130_liberty(lib)
            self.assertEqual(metadata["sha256"], hashlib.sha256(lib.read_bytes()).hexdigest())
            self.assertEqual(metadata["library_name"], "sky130_fd_sc_hd__tt_025C_1v80")
            self.assertEqual(len(names), 2)
            self.assertTrue({"sky130_fd_sc_hd__nand2_1", "sky130_fd_sc_hd__dfxtp_1"} <= names)

    def test_liberty_wrong_corner_or_missing_catalog_is_rejected(self) -> None:
        """Generic/mismatched/fast-corner file is not a typical SKY130 library."""
        examples = (
            "library(not_sky130_typical) { cell(sky130_fd_sc_hd__and2_1) {} }",
            "library(sky130_fd_sc_hd__ff_100C_1v95) { cell(sky130_fd_sc_hd__and2_1) {} }",
            "library(sky130_fd_sc_hd__tt_025C_1v80) { }",
        )
        with tempfile.TemporaryDirectory() as path:
            lib = Path(path) / "candidate.lib"
            for data in examples:
                with self.subTest(data=data):
                    lib.write_text(data, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        inspect_sky130_liberty(lib)


    def test_filename_cannot_disguise_fast_corner_as_typical(self) -> None:
        """Guardian P2: declared ff library in a tt-named file must FAIL."""
        lib_name = "sky130_fd_sc_hd__tt_025C_1v80.lib"
        declared_ff = """library(sky130_fd_sc_hd__ff_100C_1v95) {
          cell(sky130_fd_sc_hd__and2_1) { area: 3.2; }
        }"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / lib_name
            path.write_text(declared_ff, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "typical"):
                inspect_sky130_liberty(path)

    def test_mapped_area_must_belong_to_exact_top_module(self) -> None:
        """Guardian P3: a module merely ending in TOP is not the CNN top."""
        raw = """=== plantvision_tiny_cnn_pa1 ===
   Number of cells:                   2
     sky130_fd_sc_hd__nand2_1         2
   Chip area for module \\wrapper_plantvision_tiny_cnn_pa1: 12.5
"""
        stats = extract_summary(raw)
        self.assertIsNone(stats["liberty_area_if_mapped"])
        with self.assertRaisesRegex(RuntimeError, "positive top-level chip area"):
            validate_mapped_statistics(stats, {"sky130_fd_sc_hd__nand2_1"})

if __name__ == "__main__":
    unittest.main()