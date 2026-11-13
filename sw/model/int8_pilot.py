"""Train the PlantVision tomato2 FP32 baseline and evaluate candidate INT8 arithmetic.

Run from the PlantVision repository checkout:
    python sw/model/int8_pilot.py --research-root <read-only NongLam directory>

The data gate selects only PlantVillage COLOR official TRAIN, divided by leaf
group. Calibration uses TRAIN *only*; internal validation is used solely for
reporting FP32/INT8 metrics. Neither PlantDoc TEST nor the official
PlantVillage TEST is evaluated here. Do not save/check in model weights.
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

from int8_reference import calibrate_train_only, integer_predict
from plantvision_data_gate import CLASS_SETS, select_safe_samples
from tiny_cnn_pilot import TinyLeafCNN, evaluate, load_tensors


def score_integer_model(model, dataloader: DataLoader, num_classes: int) -> tuple[dict, list[int]]:
    """Evaluate integer inference on existing validation batches without calibration.

    Args:
        model: QuantizedTinyCNN produced exclusively using training images.
        dataloader: Held-out group-disjoint validation loader.
        num_classes: Number of canonical output categories.

    Returns:
        Metrics dict and one predicted ID per validation image, in loader order.
    """
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    predictions = []
    with torch.no_grad():
        for images, truth in dataloader:
            predicted, _ = integer_predict(model, images)
            p = predicted.numpy()
            predictions.extend(map(int, p))
            np.add.at(matrix, (truth.numpy(), p), 1)
    f1 = []
    for k in range(num_classes):
        tp = int(matrix[k, k])
        fp = int(matrix[:, k].sum() - tp)
        fn = int(matrix[k, :].sum() - tp)
        denom = 2 * tp + fp + fn
        f1.append((2 * tp) / denom if denom else 0.)
    return {
        "accuracy": float(matrix.trace() / matrix.sum()),
        "macro_f1": float(np.mean(f1)),
        "confusion_matrix": matrix.tolist(),
        "f1_by_class": list(map(float, f1)),
    }, predictions


def run_int8_pilot(
    research_root: Path,
    seed: int = 2026,
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = .003,
) -> dict:
    """Train and calibrate using only approved PV TRAIN and compare validation.

    Returns:
        Serializable evidence including numerical scales, integer multiplier
        coefficients, FP32/INT8 accuracy and prediction disagreements.

    Raises:
        ValueError: If parameters or source-data mapping are invalid.
    """
    if epochs < 1 or batch_size < 1 or not 0 < learning_rate < 1:
        raise ValueError("Invalid training parameters")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    train_rows, val_rows, gate = select_safe_samples(
        research_root, class_set="tomato2", seed=seed
    )
    mapping = {c: k for k, c in enumerate(CLASS_SETS["tomato2"])}
    root = research_root / "data" / "raw" / "plantvillage"
    train_data = load_tensors(root, train_rows, mapping)
    val_data = load_tensors(root, val_rows, mapping)
    order = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=order)
    train_calibration = DataLoader(train_data, batch_size=batch_size, shuffle=False)
    validation = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    model = TinyLeafCNN(2)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    start = time.perf_counter()
    for index in range(epochs):
        model.train()
        loss_sum = 0.
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)
        mean_loss = loss_sum / len(train_data)
        losses.append(round(mean_loss, 6))
        print(f"EPOCH {index+1}/{epochs} loss={mean_loss:.6f}", flush=True)

    fp_metrics = evaluate(model, validation, 2, torch.device("cpu"))
    quantized = calibrate_train_only(model, train_calibration)
    q_metrics, q_preds = score_integer_model(quantized, validation, 2)

    fp_preds = []
    model.eval()
    with torch.no_grad():
        for images, _ in validation:
            fp_preds.extend(map(int, model(images).argmax(dim=1).tolist()))
    disagreements = sum(a != b for a, b in zip(fp_preds, q_preds))
    return {
        "status": "INT8_INTEGER_REFERENCE_PILOT_NOT_RTL",
        "data_gate": gate["status"],
        "source": "PV COLOR TRAIN; leaf-group-disjoint internal validation",
        "class_set": "tomato2",
        "class_ids": list(CLASS_SETS["tomato2"]),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "train_images": len(train_data),
        "validation_images": len(val_data),
        "training_losses": losses,
        "weight_format": "signed symmetric INT8 per-layer scale; zero-point=0",
        "activation_format": "signed centered RGB INT8, post-ReLU INT8 [0,127]",
        "rounding": "nearest, halfway away from zero",
        "bias_and_accumulator": "signed INT32; reference INT64 detects overflow",
        "requant_shift": 24,
        "input_scale": 1 / 128,
        "conv1_output_scale": quantized.conv1.output_scale,
        "conv1_multiplier": quantized.conv1.multiplier,
        "conv2_output_scale": quantized.conv2.output_scale,
        "conv2_multiplier": quantized.conv2.multiplier,
        "fc_score_scale": quantized.fc.score_scale,
        "float32_internal_validation": fp_metrics,
        "int8_internal_validation": q_metrics,
        "prediction_disagreements": disagreements,
        "prediction_agreement_fraction": (len(q_preds)-disagreements)/len(q_preds),
        "accuracy_delta_int8_minus_fp32": q_metrics["accuracy"]-fp_metrics["accuracy"],
        "macro_f1_delta_int8_minus_fp32": q_metrics["macro_f1"]-fp_metrics["macro_f1"],
        "elapsed_seconds": round(time.perf_counter()-start, 2),
        "train_only_calibration": True,
        "plantdoc_test_used": False,
        "official_plantvillage_test_scored": False,
        "status_of_rtl": "NOT RUN",
        "numeric_contract": "CANDIDATE_NOT_FROZEN",
    }


def main() -> int:
    """Parse CLI arguments and print the completed INT8 pilot's evidence JSON."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--research-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=.003)
    args = p.parse_args()
    result = run_int8_pilot(
        args.research_root, args.seed, args.epochs, args.batch_size,
        args.learning_rate
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
