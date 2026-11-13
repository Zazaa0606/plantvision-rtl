"""Test two's-complement ROM layout and legal output destinations without real weights."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from weight_rom_layout import (
    activation_address,
    build_rom_images,
    convolution_weight_address,
    encode_words,
    flatten_int_tensor,
    rgb_image_to_centered_chw,
    signed_word_hex,
    write_rom_images,
)


class WeightRomLayoutTests(unittest.TestCase):
    """Validate deterministic addressing and offline generated-file restrictions."""

    def test_signed_hex_limits_and_two_complement(self) -> None:
        """Check both signed byte and bias words at their boundaries."""
        self.assertEqual(signed_word_hex(-128, 8), "80")
        self.assertEqual(signed_word_hex(-1, 8), "ff")
        self.assertEqual(signed_word_hex(127, 8), "7f")
        self.assertEqual(signed_word_hex(-2147483648, 32), "80000000")
        self.assertEqual(signed_word_hex(2147483647, 32), "7fffffff")
        for value in (-129, 128):
            with self.assertRaises(ValueError):
                signed_word_hex(value, 8)
        with self.assertRaises(ValueError):
            signed_word_hex(5, 7)

    def test_weight_index_matches_row_major_flatten(self) -> None:
        """Verify every 3x3 tap maps to the flattened memory index."""
        a = np.arange(2 * 3 * 3 * 3, dtype=np.int16).reshape(2, 3, 3, 3)
        flattened = flatten_int_tensor(a)
        for oc in range(2):
            for ic in range(3):
                for ky in range(3):
                    for kx in range(3):
                        index = convolution_weight_address(oc, ic, ky, kx, 3, 2)
                        self.assertEqual(flattened[index], int(a[oc, ic, ky, kx]))
        with self.assertRaises(IndexError):
            convolution_weight_address(2, 0, 0, 0, 3, 2)

    def test_chw_image_and_activation_address(self) -> None:
        """Keep RGB centered bytes in red, green, then blue channel planes."""
        image = np.empty((32, 32, 3), dtype=np.uint8)
        image[:, :, 0] = 255
        image[:, :, 1] = 128
        image[:, :, 2] = 0
        centered = rgb_image_to_centered_chw(image)
        self.assertEqual(len(centered), 3072)
        self.assertEqual(centered[activation_address(0, 31, 31, 32, 32, 3)], 127)
        self.assertEqual(centered[activation_address(1, 0, 0, 32, 32, 3)], 0)
        self.assertEqual(centered[activation_address(2, 0, 0, 32, 32, 3)], -128)
        with self.assertRaises(IndexError):
            activation_address(3, 0, 0, 32, 32, 3)
        with self.assertRaises(ValueError):
            rgb_image_to_centered_chw(image.astype(np.int16))

    def test_memory_hex_contains_one_word_per_line(self) -> None:
        """Ensure files are readmemh-compatible with predictable word widths."""
        self.assertEqual(encode_words([-128, 0, 127], 8), "80\n00\n7f\n")
        self.assertEqual(encode_words([0, -1], 32), "00000000\nffffffff\n")
        with self.assertRaises(TypeError):
            flatten_int_tensor(np.array([1.25], dtype=np.float32))

    def test_build_separate_memory_images(self) -> None:
        """Keep convolution and FC coefficient and bias words in separate files."""
        conv1 = SimpleNamespace(
            weights=np.array([[[[-1]]]], dtype=np.int8),
            bias=np.array([123], dtype=np.int32),
            multiplier=9206,
        )
        conv2 = SimpleNamespace(
            weights=np.array([[[[127]]]], dtype=np.int8),
            bias=np.array([-123], dtype=np.int32),
            multiplier=14487,
        )
        fc = SimpleNamespace(
            weights=np.array([[-127, 127]], dtype=np.int8),
            bias=np.array([1], dtype=np.int32),
        )
        roms = build_rom_images(SimpleNamespace(conv1=conv1, conv2=conv2, fc=fc))
        self.assertEqual(roms["conv1_w8.mem"], "ff\n")
        self.assertEqual(roms["conv2_w8.mem"], "7f\n")
        self.assertEqual(roms["fc_w8.mem"], "81\n7f\n")
        self.assertEqual(roms["conv_q24_m32.mem"], "000023f6\n00003897\n")
        self.assertEqual(len(roms), 7)

    def test_never_write_generated_weights_inside_checkout(self) -> None:
        """Reject local artifact generation under a repository root."""
        with tempfile.TemporaryDirectory(prefix="plantvision_rom_test_") as path:
            root = Path(path)
            repo = root / "repo"
            repo.mkdir()
            with self.assertRaises(ValueError):
                write_rom_images({"demo.mem": "ff\n"}, repo / "build", repo)
            write_rom_images({"demo.mem": "ff\n"}, root / "exports", repo)
            self.assertEqual((root / "exports" / "demo.mem").read_text(), "ff\n")
            self.assertFalse((repo / "build").exists())


if __name__ == "__main__":
    unittest.main()
