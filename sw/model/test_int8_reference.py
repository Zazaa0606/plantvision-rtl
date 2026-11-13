"""Independent synthetic arithmetic checks for the INT8 reference contract."""

from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn

from int8_reference import (
    INPUT_SCALE, QuantizedLayer, calibrate_and_quantize,
    convolution_accumulate, export_local_rom, fully_connected_accumulate, gap_round_half_up,
    maxpool2x2, predict_int8, quantize_image, quantize_layer,
    requantized_relu, round_away_from_zero, symmetric_weight_quantize,
)


class ReferenceQuantizationTests(unittest.TestCase):
    """Verify signed arithmetic, edge handling and deterministic reference I/O."""

    def test_round_ties_away_from_zero(self) -> None:
        """Check positive and negative half-integers without numpy rint semantics."""
        np.testing.assert_array_equal(
            round_away_from_zero(np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])),
            [-3, -2, -1, 1, 2, 3],
        )

    def test_weight_symmetry_and_zero_point(self) -> None:
        """Represent full-scale positive and negative weights without -128."""
        weights, scale = symmetric_weight_quantize(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
        np.testing.assert_array_equal(weights, [-127, -64, 0, 64, 127])
        self.assertAlmostEqual(scale, 2 / 127)

    def test_input_centering(self) -> None:
        """Preserve RGB=0,128,255 exactly as -128,0,127."""
        image = np.array([[[[(-128)/128, 0, 127/128]]]], dtype=np.float32)
        np.testing.assert_array_equal(quantize_image(image), [[[[-128, 0, 127]]]])
        with self.assertRaises(ValueError):
            quantize_image(np.array([[[[1.0]]]], dtype=np.float32))

    def test_signed_same_conv_and_bias(self) -> None:
        """Multiply signed INT8 terms, pad with integer zero and add INT32 bias."""
        weight = np.zeros((1, 1, 3, 3), dtype=np.int8)
        weight[0, 0, 1, 1] = -2
        layer = QuantizedLayer(weight, np.array([3], np.int32), 1.0, 1.0, 1.0, 1 << 24)
        inp = np.array([[[[-128, -1, 0], [1, 2, 3], [4, 5, 127]]]], dtype=np.int8)
        result = convolution_accumulate(inp, layer)
        np.testing.assert_array_equal(result, inp.astype(np.int32) * -2 + 3)
        self.assertEqual(result.dtype, np.int32)

    def test_relu_requantize_saturation_and_rounding(self) -> None:
        """Check half-up Q24, negative ReLU and unsigned-positive INT8 saturation."""
        acc = np.array([-5, -1, 0, 1, 2, 3, 254, 256, 1000], np.int32)
        out = requantized_relu(acc, 1 << 23)
        np.testing.assert_array_equal(out, [0, 0, 0, 1, 1, 2, 127, 127, 127])
        self.assertEqual(out.dtype, np.int8)

    def test_max_pool_and_gap_rounding(self) -> None:
        """Test MAX pooling positions and integer GAP half-up behavior."""
        inp = np.array([[[[1, 2, 7, 0], [3, 4, 5, 6], [2, 1, 0, 8], [0, 0, 5, 9]]]], np.int8)
        pooled = maxpool2x2(inp)
        np.testing.assert_array_equal(pooled, [[[[4, 7], [2, 9]]]])
        np.testing.assert_array_equal(gap_round_half_up(pooled), [[6]])

    def test_fc_common_int32_score_and_ties(self) -> None:
        """Compare class scores without per-output scale mismatches."""
        layer = QuantizedLayer(
            np.array([[2, -1], [-1, 2]], np.int8),
            np.array([1, -1], np.int32), 0.1, 0.01, None, None,
        )
        gap = np.array([[10, 20], [5, 5]], np.int8)
        scores = fully_connected_accumulate(gap, layer)
        np.testing.assert_array_equal(scores, [[1, 29], [6, 4]])
        self.assertEqual(scores.dtype, np.int32)

    def test_quantized_bias_and_positive_multiplier(self) -> None:
        """Check output tensor scale, INT32 bias quantization and sign."""
        layer = quantize_layer(np.full((1, 1, 3, 3), 127.0), np.array([-0.5]), 0.25, 0.5)
        self.assertEqual(layer.weight.dtype, np.int8)
        self.assertEqual(int(layer.weight[0, 0, 0, 0]), 127)
        self.assertEqual(int(layer.bias[0]), -2)
        self.assertEqual(layer.multiplier, 1 << 23)

    def test_full_multichannel_convolution_against_scalar_mac(self) -> None:
        """Independently verify kernel order, channel order, border padding and signs."""
        rng = np.random.default_rng(2)
        x = rng.integers(-4, 5, (2, 2, 5, 4), dtype=np.int8)
        w = rng.integers(-4, 5, (3, 2, 3, 3), dtype=np.int8)
        bias = np.array([13, -7, 1], np.int32)
        layer = QuantizedLayer(w, bias, 0.1, 0.1, 0.1, 1 << 24)
        actual = convolution_accumulate(x, layer)
        expected = np.zeros((2, 3, 5, 4), np.int32)
        for batch in range(2):
            for outc in range(3):
                for y in range(5):
                    for xx in range(4):
                        accumulator = int(bias[outc])
                        for inc in range(2):
                            for ky in range(3):
                                for kx in range(3):
                                    iy, ix = y + ky - 1, xx + kx - 1
                                    if 0 <= iy < 5 and 0 <= ix < 4:
                                        accumulator += int(x[batch, inc, iy, ix]) * int(w[outc, inc, ky, kx])
                        expected[batch, outc, y, xx] = accumulator
        np.testing.assert_array_equal(actual, expected)

    def test_int32_accumulator_overflow_is_rejected(self) -> None:
        """Reject wrapping signed-INT32 accumulators rather than hiding overflow."""
        x = np.array([[[[127]]]], np.int8)
        w = np.zeros((1, 1, 3, 3), np.int8)
        w[0, 0, 1, 1] = 127
        layer = QuantizedLayer(w, np.array([(1 << 31) - 1], np.int32), 0.1, 0.1, 0.1, 1 << 24)
        with self.assertRaises(OverflowError):
            convolution_accumulate(x, layer)

    def test_local_rom_serialization_is_twos_complement(self) -> None:
        """Ensure hardware .mem words preserve sign and PyTorch tensor ordering."""
        layer = QuantizedLayer(
            np.array([[[[-1, 127], [-128, 0]]]], dtype=np.int8),
            np.array([-1], np.int32), 0.1, 0.1, 0.1, 1234,
        )
        fc = QuantizedLayer(
            np.array([[-1, 2]], dtype=np.int8),
            np.array([-7], np.int32), 0.1, 0.1, None, None,
        )
        from int8_reference import QuantizedCNN
        network = QuantizedCNN(layer, layer, fc, 0.1, 0.1)
        with tempfile.TemporaryDirectory(prefix="plantvision_rom_") as directory:
            manifest = export_local_rom(network, directory)
            self.assertEqual((Path(directory) / "conv1_weight.mem").read_text().splitlines(), ["FF", "7F", "80", "00"])
            self.assertEqual((Path(directory) / "conv1_bias.mem").read_text().strip(), "FFFFFFFF")
            self.assertEqual((Path(directory) / "fc_weight.mem").read_text().splitlines(), ["FF", "02"])
            self.assertEqual(manifest["entries"]["fc_weight.mem"]["word_count"], 2)

    def test_rom_export_rejects_git_checkout(self) -> None:
        """Prevent a generated checkpoint/weight dump inside a source checkout."""
        from int8_reference import QuantizedCNN
        layer = QuantizedLayer(
            np.array([[[[1]]]], np.int8), np.array([0], np.int32), 0.1, 0.1, 0.1, 1
        )
        network = QuantizedCNN(layer, layer, layer, 0.1, 0.1)
        with tempfile.TemporaryDirectory(prefix="plantvision_git_guard_") as directory:
            (Path(directory) / ".git").mkdir()
            with self.assertRaisesRegex(ValueError, "Git checkout"):
                export_local_rom(network, Path(directory) / "weights")

    def test_two_conv_integer_inference_is_deterministic(self) -> None:
        """Run the full synthetic 32x32 CNN without any external data or test set."""
        torch.manual_seed(2026)
        class Mini(nn.Module):
            """Synthetic fixture with the same channel dimensions as PlantVision."""
            def __init__(self) -> None:
                """Create two convolutions and a common-scale FC layer."""
                super().__init__()
                self.conv1 = nn.Conv2d(3, 4, 3, padding=1)
                self.conv2 = nn.Conv2d(4, 8, 3, padding=1)
                self.fc = nn.Linear(8, 2)
        model = Mini().eval()
        generator = np.random.default_rng(2026)
        raw = generator.integers(0, 256, (6, 3, 32, 32), dtype=np.uint8)
        normalized = (raw.astype(np.float32) - 128.0) / 128.0
        quant = calibrate_and_quantize(model, torch.from_numpy(normalized[:4]))
        scores1, prediction1 = predict_int8(normalized[4:], quant)
        scores2, prediction2 = predict_int8(normalized[4:], quant)
        np.testing.assert_array_equal(scores1, scores2)
        np.testing.assert_array_equal(prediction1, prediction2)
        self.assertEqual(scores1.shape, (2, 2))
        self.assertEqual(scores1.dtype, np.int32)
        self.assertTrue(np.all(prediction1 >= 0))
        self.assertTrue(np.all(prediction1 < 2))


if __name__ == "__main__":
    unittest.main()
