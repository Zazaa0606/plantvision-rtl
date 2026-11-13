"""Run a train-only-calibrated INT8 vs FLOAT32 comparison for PlantVision D1.

The source data gate is responsible for selecting PlantVillage COLOR TRAIN
and its internal leaf-group-disjoint validation split. This experiment never
opens PlantDoc or evaluates PlantVillage official TEST. No model checkpoints,
model weights, dataset images or metadata are written into the repository.

The result is numeric-contract feasibility evidence, NOT synthesizable RTL,
not a frozen D0/D1 specification, and not independent RTL verification.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from plantvision_data_gate import CLASS_SETS, select_safe_samples
from tiny_cnn_pilot import TinyLeafCNN, load_tensors
from int8_reference import calibrate_and_quantize, export_local_rom, predict_int8


def classification_metrics(truth: np.ndarray, predicted: np.ndarray, classes: int) -> dict:
    """Compute reproducible classification metrics with true labels as matrix rows.

    Raises:
        ValueError: If predictions differ in length or are outside class range.
    """
    truth = np.asarray(truth, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=np.int64)
    if truth.shape != predicted.shape or truth.ndim != 1 or truth.size == 0:
        raise ValueError("Prediction and truth must be same-size nonempty 1D arrays")
    if np.any(truth < 0) or np.any(truth >= classes) or np.any(predicted < 0) or np.any(predicted >= classes):
        raise ValueError("Class index out of bounds")
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    f1_by_class = []
    for index in range(classes):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        f1_by_class.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return {
        "confusion_matrix": matrix.tolist(),
        "accuracy": float(matrix.trace() / truth.size),
        "macro_f1": float(np.mean(f1_by_class)),
        "f1_by_class": f1_by_class,
    }


def run_experiment(
    research_root: Path,
    seed: int = 2026,
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 0.003,
    export_weights_dir: Path | None = None,
) -> dict:
    """Train one FLOAT32 baseline, calibrate on TRAIN and compare both models.

    Args:
        research_root: Read-only Nông Lâm checkout with local dataset metadata.
        seed: Random seed for reproducible leaf-group split and model training.
        epochs: Training epochs, positive integer.
        batch_size: Mini-batch size, positive integer.
        learning_rate: Positive Adam learning rate.
        export_weights_dir: Optional explicit local output outside a Git checkout.

    Returns:
        JSON-serializable report of validation predictions, accuracy deltas,
        integer scales, Q24 multipliers and data/RTL verification scope.
    """
    if epochs < 1 or batch_size < 1 or not 0.0 < learning_rate < 1.0:
        raise ValueError("Invalid epochs, batch_size or learning_rate")
    start = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train_rows, validation_rows, gate = select_safe_samples(research_root, "tomato2", seed)
    class_names = list(CLASS_SETS["tomato2"])
    class_ids = {name: index for index, name in enumerate(class_names)}
    pv_root = Path(research_root) / "data" / "raw" / "plantvillage"
    train_data = load_tensors(pv_root, train_rows, class_ids)
    val_data = load_tensors(pv_root, validation_rows, class_ids)
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = TinyLeafCNN(len(class_names)).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_losses = []
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)
        train_losses.append(round(loss_sum / len(train_data), 6))
        print(f"EPOCH {epoch + 1}/{epochs}: loss={train_losses[-1]:.6f}", flush=True)

    # Only TRAIN input tensors are permitted for output activation calibration.
    quantized = calibrate_and_quantize(model, train_data.tensors[0], batch_size=batch_size)
    if export_weights_dir is not None:
        source_root = Path(research_root).resolve()
        export_root = Path(export_weights_dir).expanduser().resolve()
        if export_root == source_root or source_root in export_root.parents:
            raise ValueError("Refusing to export model artifacts into Nông Lâm source data")
        export_local_rom(quantized, export_root)
    model.eval()
    float_predictions = []
    integer_predictions = []
    y_true = []
    with torch.no_grad():
        for images, labels in DataLoader(val_data, batch_size=32, shuffle=False):
            float_logits = model(images).cpu().numpy()
            int32_logits, integer_class_ids = predict_int8(images.numpy(), quantized)
            if int32_logits.dtype != np.int32:
                raise AssertionError("INT8 reference must output signed INT32 logits")
            float_predictions.extend(np.argmax(float_logits, axis=1).tolist())
            integer_predictions.extend(integer_class_ids.tolist())
            y_true.extend(labels.numpy().tolist())

    float_predictions = np.asarray(float_predictions, dtype=np.int64)
    integer_predictions = np.asarray(integer_predictions, dtype=np.int64)
    truth = np.asarray(y_true, dtype=np.int64)
    fp32_metrics = classification_metrics(truth, float_predictions, len(class_names))
    int8_metrics = classification_metrics(truth, integer_predictions, len(class_names))
    differences = int(np.count_nonzero(float_predictions != integer_predictions))
    return {
        "status": "D1_INT8_CANDIDATE_NOT_FROZEN",
        "source": "PlantVillage COLOR TRAIN with leaf-group-disjoint internal validation",
        "class_names": class_names,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "train_samples": len(train_data),
        "validation_samples": len(val_data),
        "parameter_count": sum(x.numel() for x in model.parameters()),
        "weight_exported_locally": export_weights_dir is not None,
        "train_losses": train_losses,
        "float32_validation": fp32_metrics,
        "int8_validation": int8_metrics,
        "int8_minus_float32_accuracy_pp": 100 * (int8_metrics["accuracy"] - fp32_metrics["accuracy"]),
        "int8_minus_float32_macro_f1": int8_metrics["macro_f1"] - fp32_metrics["macro_f1"],
        "prediction_disagreements": differences,
        "prediction_disagreement_fraction": differences / truth.size,
        "contract_candidate": {
            "input_offset": -128,
            "input_scale": 1.0 / 128,
            "weight_quantization": "symmetric signed INT8 per-layer, zero-point 0, [-127,127]",
            "bias_type": "signed INT32",
            "accumulator_type": "signed INT32",
            "requantization": "positive Q24 integer multiplier; round-half-up after ReLU; clamp [0,127]",
            "gap": "sum over 16x16, integer round-half-up division by 256",
            "fc": "signed INT32 common-scale logits; argmax tie -> lowest class ID",
            "conv1": {
                "weight_scale": quantized.conv1.weight_scale,
                "output_scale": quantized.act1_scale,
                "multiplier_q24": quantized.conv1.multiplier,
                "bias_min": int(quantized.conv1.bias.min()),
                "bias_max": int(quantized.conv1.bias.max()),
            },
            "conv2": {
                "weight_scale": quantized.conv2.weight_scale,
                "output_scale": quantized.act2_scale,
                "multiplier_q24": quantized.conv2.multiplier,
                "bias_min": int(quantized.conv2.bias.min()),
                "bias_max": int(quantized.conv2.bias.max()),
            },
            "fc": {
                "weight_scale": quantized.fc.weight_scale,
                "output_score_scale": quantized.fc.weight_scale * quantized.act2_scale,
                "bias_min": int(quantized.fc.bias.min()),
                "bias_max": int(quantized.fc.bias.max()),
            },
        },
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "plantdoc_test_used": False,
        "plantvillage_official_test_scored": False,
        "calibration_input": "TRAIN ONLY; never validation or test",
        "data_gate_status": gate["status"],
        "rtl_bit_exact_comparison": "NOT RUN — no synthesizable RTL to compare",
        "ppa": "NOT RUN",
        "data_gate_open": "Mapping/image QA and leaf-group coverage still pending human review",
    }


def main() -> int:
    """Parse reproducible CLI flags and print the D1 candidate result as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--export-weights-dir", type=Path, default=None)
    args = parser.parse_args()
    result = run_experiment(
        args.research_root, args.seed, args.epochs, args.batch_size, args.learning_rate, args.export_weights_dir
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
