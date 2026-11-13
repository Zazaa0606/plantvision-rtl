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
