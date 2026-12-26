"""Independent small-tensor regression cases for candidate INT8 arithmetic.

These tests cover integer mathematics and interfaces but do not demonstrate
equivalence against synthesizable SystemVerilog or verify a physical device.
"""

from __future__ import annotations

import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from int8_reference import (
    INT32_MAX,
    QuantizedConv,
    QuantizedFC,
    QuantizedTinyCNN,
    SHIFT,
    activation_scale,
    calibrate_train_only,
    checked_int32,
    integer_conv_relu,
    integer_predict,
    quantize_conv,
    quantize_fc,
    rounded_divide,
    symmetric_weight,
)
from tiny_cnn_pilot import TinyLeafCNN


class IntegerReferenceTests(unittest.TestCase):
    """Check signed arithmetic, saturation, valid RGB and complete integer flow."""

    def setUp(self) -> None:
        """Avoid nondeterministic Torch CPU thread pools in regression cases."""
        torch.set_num_threads(1)

    def test_half_away_signed_division(self) -> None:
        """Round -2.5 and +2.5 away from zero without Python float ties."""
        x = torch.tensor([-5, -3, -1, 0, 1, 3, 5], dtype=torch.int64)
        self.assertEqual(rounded_divide(x, 2).tolist(), [-3, -2, -1, 0, 1, 2, 3])
        with self.assertRaises(ValueError):
            rounded_divide(x, 0)

    def test_int32_overflow_is_detected(self) -> None:
        """Refuse to hide an overflowing signed accumulator in int64 storage."""
        checked_int32(torch.tensor([INT32_MAX, -INT32_MAX], dtype=torch.int64))
        with self.assertRaises(OverflowError):
            checked_int32(torch.tensor([INT32_MAX + 1], dtype=torch.int64))

    def test_signed_weight_quantization(self) -> None:
        """Quantization must use signed symmetric -127..127 and no zero offset."""
        w = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        q, scale = symmetric_weight(w)
        self.assertEqual(q.tolist(), [-127, -64, 0, 64, 127])
        self.assertAlmostEqual(scale, 2 / 127)
        self.assertGreater(activation_scale(0), 0)
        with self.assertRaises(ValueError):
            activation_scale(-1)

    def test_zero_weight_policy(self) -> None:
        """Exercise the existing floor, zero Q24, bias bounds and a sparse control."""
        conv = nn.Conv2d(1, 1, 3, padding=1)
        fc = nn.Linear(2, 2)
        with torch.no_grad():
            for layer in (conv, fc):
                layer.weight.zero_()
                layer.bias.zero_()
                values, scale = symmetric_weight(layer.weight)
                self.assertEqual(scale, 1e-12)
                self.assertFalse(values.any())
            with self.assertRaisesRegex(ValueError, "Q24 multiplier"):
                quantize_conv(conv, 1 / 128, 1 / 127)
            zero = quantize_conv(conv, 1 / 128, activation_scale(0))
            self.assertEqual(zero.multiplier, 131072)
            self.assertFalse(integer_conv_relu(torch.ones((1, 1, 2, 2), dtype=torch.int64), zero).any())
            self.assertEqual(quantize_fc(fc, 1 / 128).score_scale, 1e-12 / 128)
            for layer in (conv, fc):
                layer.bias.fill_(1.0)
            with self.assertRaises(OverflowError):
                quantize_conv(conv, 1 / 128, 1 / 127)
            with self.assertRaises(OverflowError):
                quantize_fc(fc, 1 / 128)
            fc.weight[0, 0] = 1.0
            self.assertEqual(symmetric_weight(fc.weight)[1], 1 / 127)

    def test_ordered_cancellation(self) -> None:
        """Mirror the RTL vectors. The same final sum can be legal or overflow."""
        image = torch.full((1, 3, 4, 4), 1 / 128)
        for stage, tap in ((0, 4), (0, 7), (1, 4), (1, 7), (2, 0), (3, 0)):
            for sign in (-1, 1):
                for abort in (True, False):
                    with self.subTest(stage=stage, tap=tap, sign=sign, abort=abort):
                        c1 = QuantizedConv(torch.zeros(4, 3, 3, 3, dtype=torch.int64),
                                           torch.ones(4, dtype=torch.int64), 1 << SHIFT, 1.0)
                        c2 = QuantizedConv(torch.zeros(8, 4, 3, 3, dtype=torch.int64),
                                           torch.ones(8, dtype=torch.int64), 1 << SHIFT, 1.0)
                        fc = QuantizedFC(torch.zeros(2, 8, dtype=torch.int64),
                                         torch.zeros(2, dtype=torch.int64), 1.0)
                        target = (c1, c2, fc, fc)[stage]
                        channel = int(stage == 3)
                        limit = INT32_MAX if sign == 1 else -INT32_MAX - 1
                        target.bias[channel] = limit
                        delta = sign if abort else -sign
                        weights = target.weights[channel].view(-1)
                        weights[tap], weights[tap + 1] = delta, -delta
                        # The left tap is padding at x=0. At the right edge it
                        # keeps every final sum legal despite the missing tap.
                        if stage < 2 and abort:
                            weights[tap - 1] = -delta
                        net = QuantizedTinyCNN(c1, c2, fc)
                        if abort:
                            with self.assertRaisesRegex(OverflowError, "INT32"):
                                integer_predict(net, image)
                        else:
                            pred, scores = integer_predict(net, image)
                            expected = [0, 0]
                            if stage >= 2:
                                expected[channel] = limit
                            self.assertEqual(scores.tolist(), [expected])
                            self.assertEqual(pred.item(), int(expected[1] > expected[0]))

    def test_convolution_signed_bias_relu_and_saturation(self) -> None:
        """Match a hand-computed center-tap convolution at image boundaries."""
        weights = torch.zeros((1, 1, 3, 3), dtype=torch.int64)
        weights[0, 0, 1, 1] = -1
        layer = QuantizedConv(
            weights=weights,
            bias=torch.tensor([10], dtype=torch.int64),
            multiplier=1 << SHIFT,
            output_scale=1.0,
        )
        inputs = torch.tensor([[[[30, -30], [0, -128]]]], dtype=torch.int64)
        result = integer_conv_relu(inputs, layer)
        self.assertEqual(result.flatten().tolist(), [0, 40, 10, 127])

    def test_general_3x3_integer_conv_matches_scalar_reference(self) -> None:
        """Cross-check full kernel indexing against independent Python scalar loops."""
        weights = torch.tensor(
            [
                [
                    [[1, -2, 3], [0, 4, -1], [2, 0, -3]],
                    [[-1, 0, 1], [2, -2, 3], [0, 1, -1]],
                ],
                [
                    [[-2, 1, 0], [3, -1, 2], [0, 1, 1]],
                    [[0, -1, 3], [1, -3, 2], [-2, 1, 0]],
                ],
            ], dtype=torch.int64
        )
        image = torch.tensor(
            [[[[2, -1, 3], [5, 0, -2], [1, 4, -3]],
              [[-3, 1, 2], [0, 4, 5], [-2, 1, -1]]]], dtype=torch.int64
        )
        biases = [3, -4]
        layer = QuantizedConv(
            weights, torch.tensor(biases), 1 << (SHIFT - 1), 1.0
        )
        got = integer_conv_relu(image, layer)
        expected = torch.zeros((1, 2, 3, 3), dtype=torch.int64)
        for out_channel in range(2):
            for y in range(3):
                for x in range(3):
                    total = biases[out_channel]
                    for channel in range(2):
                        for dy in range(3):
                            for dx in range(3):
                                yy, xx = y + dy - 1, x + dx - 1
                                pixel = int(image[0, channel, yy, xx]) if 0 <= yy < 3 and 0 <= xx < 3 else 0
                                total += int(weights[out_channel, channel, dy, dx]) * pixel
                    expected[0, out_channel, y, x] = min(127, max(0, (max(0, total) + 1) // 2))
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_requant_multiplier_is_explicit(self) -> None:
        """Confirm fixed Q24 scaling, not a hidden float operation at runtime."""
        module = nn.Conv2d(1, 1, 3, padding=1, bias=True)
        with torch.no_grad():
            module.weight.zero_()
            module.weight[0, 0, 1, 1] = 127.0
            module.bias.zero_()
        layer = quantize_conv(module, input_scale=1.0, output_scale=127.0)
        self.assertEqual(layer.multiplier, round((1 << SHIFT) / 127))
        image = torch.tensor([[[[1, 2], [3, 4]]]], dtype=torch.int64)
        self.assertEqual(integer_conv_relu(image, layer).flatten().tolist(),
                         [1, 2, 3, 4])

    def test_q24_multiplier_is_rejected_before_int64_overflow(self) -> None:
        """Protect integer requantization from an overflowing INT64 product."""
        weight = torch.zeros((1, 1, 3, 3), dtype=torch.int64)
        input_data = torch.zeros((1, 1, 2, 2), dtype=torch.int64)
        bias = torch.tensor([INT32_MAX], dtype=torch.int64)
        huge = QuantizedConv(weight, bias, 1 << 34, 1.0)
        with self.assertRaisesRegex(ValueError, "Q24 multiplier"):
            integer_conv_relu(input_data, huge)
        largest_legal = QuantizedConv(weight, bias, INT32_MAX, 1.0)
        result = integer_conv_relu(input_data, largest_legal)
        self.assertEqual(result.flatten().tolist(), [127] * 4)

    def test_exact_unfold_rejects_non_int8_activation(self) -> None:
        """Refuse lossy float32 unfolding of 16,777,217 or out-of-domain values."""
        weight = torch.zeros((1, 1, 3, 3), dtype=torch.int64)
        weight[0, 0, 1, 1] = 1
        layer = QuantizedConv(
            weight, torch.tensor([-16777216], dtype=torch.int64),
            1 << SHIFT, 1.0,
        )
        for value in (128, -129, 16777217):
            with self.subTest(value=value):
                image = torch.full((1, 1, 2, 2), value, dtype=torch.int64)
                with self.assertRaisesRegex(ValueError, "signed INT8"):
                    integer_conv_relu(image, layer)
        valid = torch.tensor([[[[-128, 127], [0, 1]]]], dtype=torch.int64)
        got = integer_conv_relu(valid, QuantizedConv(
            weight, torch.tensor([0]), 1 << SHIFT, 1.0,
        ))
        self.assertEqual(got.flatten().tolist(), [0, 127, 0, 1])

    def test_quantization_rejects_q24_multiplier_exceeding_signed_int32(self) -> None:
        """Ensure exported Q24 scaling is compatible with the RTL word contract."""
        module = nn.Conv2d(1, 1, 3, padding=1)
        with torch.no_grad():
            module.weight.fill_(1.0)
            module.bias.zero_()
        with self.assertRaisesRegex(ValueError, "Q24 multiplier"):
            quantize_conv(module, input_scale=1.0, output_scale=1e-5)

    def test_complete_integer_forward_and_pixel_centering(self) -> None:
        """Apply input centering, integer maxpool/GAP and signed-class scores."""
        w1 = torch.zeros((1, 3, 3, 3), dtype=torch.int64)
        w1[0, 0, 1, 1] = 1
        w2 = torch.zeros((1, 1, 3, 3), dtype=torch.int64)
        w2[0, 0, 1, 1] = 1
        first = QuantizedConv(w1, torch.tensor([0]), 1 << SHIFT, 1.0)
        second = QuantizedConv(w2, torch.tensor([0]), 1 << SHIFT, 1.0)
        fc = QuantizedFC(torch.tensor([[-1], [1]], dtype=torch.int64),
                         torch.tensor([0, 0]), 1.0)
        network = QuantizedTinyCNN(first, second, fc)
        image = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
        image[:, 0, :, :] = 127 / 128
        pred, scores = integer_predict(network, image)
        self.assertEqual(pred.tolist(), [1])
        self.assertEqual(scores.tolist(), [[-127, 127]])

    def test_fractional_or_out_of_range_pixels_are_rejected(self) -> None:
        """Reject values that cannot arise from uint8 input minus 128."""
        w1 = torch.zeros((1, 3, 3, 3), dtype=torch.int64)
        w2 = torch.zeros((1, 1, 3, 3), dtype=torch.int64)
        net = QuantizedTinyCNN(
            QuantizedConv(w1, torch.tensor([0]), 1 << SHIFT, 1.0),
            QuantizedConv(w2, torch.tensor([0]), 1 << SHIFT, 1.0),
            QuantizedFC(torch.tensor([[1], [-1]]), torch.tensor([0, 0]), 1.0),
        )
        for value in (0.25 / 128, 1.5):
            with self.subTest(value=value):
                inputs = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
                inputs[0, 0, 0, 0] = value
                with self.assertRaises(ValueError):
                    integer_predict(net, inputs)

    def test_train_calibration_yields_int32_biased_layers(self) -> None:
        """Produce a serializable numeric contract without reading test data."""
        torch.manual_seed(4)
        model = TinyLeafCNN(2)
        data = TensorDataset(
            torch.zeros((2, 3, 32, 32)), torch.tensor([0, 1])
        )
        loader = DataLoader(data, batch_size=1, shuffle=False)
        contract = calibrate_train_only(model, loader)
        self.assertGreater(contract.conv1.output_scale, 0)
        self.assertGreater(contract.conv2.output_scale, 0)
        self.assertGreater(contract.conv1.multiplier, 0)
        self.assertTrue(all(-127 <= int(x) <= 127 for x in contract.conv1.weights.flatten()))
        self.assertTrue(all(-127 <= int(x) <= 127 for x in contract.conv2.weights.flatten()))
        prediction, scores = integer_predict(contract, torch.zeros((1, 3, 32, 32)))
        self.assertEqual(tuple(prediction.shape), (1,))
        self.assertEqual(tuple(scores.shape), (1, 2))


if __name__ == "__main__":
    unittest.main()
