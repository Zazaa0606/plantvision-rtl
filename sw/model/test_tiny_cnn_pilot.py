"""Test the float32 CNN pilot's API, preprocessing and metric calculations."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from plantvision_data_gate import LeafSample
from tiny_cnn_pilot import TinyLeafCNN, evaluate, load_tensors


class PilotUnitTests(unittest.TestCase):
    """Verify software-pilot contracts independent of the actual leaf dataset."""

    def test_class_count_and_output_shape(self) -> None:
        """Produce one class score per requested target, without probabilities."""
        for classes in (2, 4):
            with self.subTest(classes=classes):
                model = TinyLeafCNN(classes)
                inputs = torch.zeros((3, 3, 32, 32))
                self.assertEqual(tuple(model(inputs).shape), (3, classes))

    def test_small_model_parameter_counts(self) -> None:
        """Keep the exploratory architecture within the stated resource budget."""
        self.assertEqual(sum(x.numel() for x in TinyLeafCNN(2).parameters()), 426)
        self.assertEqual(sum(x.numel() for x in TinyLeafCNN(4).parameters()), 444)

    def test_rgb_uint8_input_shift(self) -> None:
        """Verify the pilot's (pixel-128)/128 scaling and channel order."""
        with tempfile.TemporaryDirectory(prefix="plantvision_pilot_") as directory:
            root = Path(directory)
            image_path = root / "color" / "Tomato___healthy" / "sample.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (256, 256), color=(255, 0, 128)).save(image_path)
            sample = LeafSample(
                "color/Tomato___healthy/sample.png",
                "tomato__healthy",
                "Tomato___healthy",
                "Tomato___healthy:::1.0",
            )
            tensors = load_tensors(root, [sample], {"tomato__healthy": 0})
            image, label = tensors[0]
            self.assertEqual(tuple(image.shape), (3, 32, 32))
            self.assertEqual(label.item(), 0)
            np.testing.assert_allclose(
                image[:, 0, 0].numpy(), [(255 - 128) / 128, -1.0, 0.0],
                rtol=0, atol=1e-6,
            )

    def test_metrics_for_mixed_correct_and_incorrect_predictions(self) -> None:
        """Check matrix orientation, accuracy and macro-F1 independently."""
        class FixedDecision(nn.Module):
            """Produce reproducible logits from one synthetic input bit."""

            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                """Return class 1 for positive markers, else class 0."""
                value = inputs[:, 0, 0, 0]
                return torch.stack((1 - value, value), dim=1)

        images = torch.zeros(4, 3, 32, 32)
        images[:, 0, 0, 0] = torch.tensor([0.0, 1.0, 1.0, 1.0])
        labels = torch.tensor([0, 0, 1, 1])
        dataloader = DataLoader(TensorDataset(images, labels), batch_size=2)
        metrics = evaluate(FixedDecision(), dataloader, 2, torch.device("cpu"))
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 4 / 5) / 2)


if __name__ == "__main__":
    unittest.main()
