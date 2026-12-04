"""Synthetic regression tests for D1 metric calculations and INT8 runner wiring."""

from __future__ import annotations

import unittest

import numpy as np

from int8_experiment import classification_metrics, run_experiment


class Int8ExperimentTests(unittest.TestCase):
    """Check validation metric math and reproducible integer-vs-float reports."""

    def test_metrics_confusion_orientation(self) -> None:
        """Make true labels the rows and predictions the columns."""
        truth = np.array([0, 0, 0, 1, 1, 1])
        predicted = np.array([0, 0, 1, 0, 1, 1])
        metrics = classification_metrics(truth, predicted, 2)
        self.assertEqual(metrics["confusion_matrix"], [[2, 1], [1, 2]])
        self.assertAlmostEqual(metrics["accuracy"], 4 / 6)
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 3)

    def test_metrics_reject_invalid_class_index(self) -> None:
        """Never silently clip class labels or predictions."""
        with self.assertRaises(ValueError):
            classification_metrics(np.array([0, 2]), np.array([0, 1]), 2)
        with self.assertRaises(ValueError):
            classification_metrics(np.array([0]), np.array([0, 1]), 2)

    def test_runner_with_synthetic_selection(self) -> None:
        """Exercise one training epoch, TRAIN-only calibration and JSON report shape."""
        # In the actual project, the gate loads only PlantVillage safe TRAIN rows.
        # The test injection below avoids accessing private datasets.
        from unittest.mock import patch
        from torch.utils.data import TensorDataset
        import torch
        from pathlib import Path
        generator = np.random.default_rng(55)
        train = torch.from_numpy(
            (generator.integers(0, 256, (12, 3, 32, 32), dtype=np.uint8).astype(np.float32) - 128)/128
        )
        val = torch.from_numpy(
            (generator.integers(0, 256, (6, 3, 32, 32), dtype=np.uint8).astype(np.float32) - 128)/128
        )
        gate = (["train"]*12, ["val"]*6, {"status": "SYNTHETIC_ONLY"})
        def synthetic_loader(root, rows, class_ids):
            """Return an in-memory synthetic TRAIN or validation sample batch."""
            data = train if rows[0] == "train" else val
            labels = torch.tensor([n % 2 for n in range(len(data))], dtype=torch.long)
            return TensorDataset(data, labels)
        with patch("int8_experiment.select_safe_samples", return_value=gate), patch(
            "int8_experiment.load_tensors", side_effect=synthetic_loader
        ):
            results = run_experiment(Path("not-used-by-test"), epochs=1, batch_size=4)
        self.assertEqual(results["parameter_count"], 426)
        self.assertEqual(results["train_samples"], 12)
        self.assertEqual(results["validation_samples"], 6)
        self.assertFalse(results["plantdoc_test_used"])
        self.assertFalse(results["plantvillage_official_test_scored"])
        self.assertEqual(results["calibration_input"], "TRAIN ONLY; never validation or test")
        self.assertEqual(results["rtl_bit_exact_comparison"], "NOT RUN — no synthesizable RTL to compare")
        self.assertEqual(sum(sum(row) for row in results["int8_validation"]["confusion_matrix"]), 6)


if __name__ == "__main__":
    unittest.main()
