"""Cross-check Conv1 scalar smoke golden against the existing INT8 Torch reference.

These small deterministic synthetic tensors are not a dataset evaluation.
No Leaf/PlantDoc TEST image, trained checkpoint or calibration is used here.
"""

from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

import torch

from int8_reference import QuantizedConv, integer_conv_relu, rounded_divide

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from conv1_pool_smoke import calculate_golden, quantize


class Conv1PoolGoldenTests(unittest.TestCase):
    """Ensure two independent Python formulations agree before testing RTL."""

    def setUp(self) -> None:
        """Keep deterministic Torch CPU arithmetic single-threaded in unit tests."""
        torch.set_num_threads(1)

    def test_q24_matches_existing_rounded_divide(self) -> None:
        """Cross-check signed extreme inputs and positive 32-bit multipliers."""
        rng = random.Random(20261117)
        vectors = [
            (-2147483648, 1), (-1, 1), (0, 1), (1, 1),
            (1, 1 << 23), (1, 1 << 24), (2, 1 << 22),
            (127, 1 << 24), (2147483647, 2147483647),
        ]
        vectors.extend(
            (rng.randint(-2147483648, 2147483647), rng.randint(1, 2147483647))
            for _ in range(200)
        )
        for acc, multiplier in vectors:
            with self.subTest(acc=acc, multiplier=multiplier):
                value = torch.tensor([max(acc, 0) * multiplier], dtype=torch.int64)
                ref = rounded_divide(value, 1 << 24).clamp(0, 127)
                self.assertEqual(quantize(acc, multiplier), int(ref.item()))

    def test_convolution_and_pool_match_integer_reference(self) -> None:
        """Compare every quantized feature and pooled word to PyTorch golden."""
        cases = [
            ((2, 2, 1, 1), 1 << 24, 1),
            ((4, 4, 3, 2), 9206, 2),
            ((6, 4, 1, 3), 1 << 23, 3),
            ((32, 32, 3, 4), 9206, 4),
            ((16, 16, 4, 8), 14487, 5),
        ]
        for (width, height, cin, cout), multiplier, seed in cases:
            with self.subTest(dimensions=(width, height, cin, cout)):
                rng = random.Random(seed)
                x = [rng.randint(-128, 127) for _ in range(width * height * cin)]
                weights = [
                    rng.randint(-127, 127) for _ in range(cout * cin * 9)
                ]
                biases = [rng.randint(-1000, 1000) for _ in range(cout)]
                scalar_feature, scalar_pool = calculate_golden(
                    x, weights, biases, (width, height, cin, cout), multiplier
                )
                image = torch.tensor(x, dtype=torch.int64).reshape(
                    1, cin, height, width
                )
                layer = QuantizedConv(
                    weights=torch.tensor(weights, dtype=torch.int64).reshape(
                        cout, cin, 3, 3
                    ),
                    bias=torch.tensor(biases, dtype=torch.int64),
                    multiplier=multiplier,
                    output_scale=1.0,
                )
                torch_feature = integer_conv_relu(image, layer)
                pooled = torch_feature.reshape(
                    1, cout, height // 2, 2, width // 2, 2
                ).amax(dim=(3, 5))
                self.assertEqual(scalar_feature, torch_feature.flatten().tolist())
                self.assertEqual(scalar_pool, pooled.flatten().tolist())

    def test_golden_rejects_signed_int32_overflow(self) -> None:
        """Ensure expected vectors do not silently wrap on a malformed setup."""
        with self.assertRaises(OverflowError):
            calculate_golden(
                image=[127] * 4,
                weights=[127] * 9,
                biases=[(1 << 31) - 1],
                dimensions=(2, 2, 1, 1),
                multiplier=1 << 24,
            )


if __name__ == "__main__":
    unittest.main()