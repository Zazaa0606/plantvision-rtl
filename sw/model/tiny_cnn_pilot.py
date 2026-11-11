"""Small float32 CNN feasibility pilot on safe PlantVillage COLOR training groups.

Only the verified, group-disjoint PlantVillage TRAIN/validation selection from
plantvision_data_gate.py is permitted as input. PlantDoc TEST and the original
PlantVillage TEST images are never loaded, evaluated or used for tuning.

This is a software feasibility study, NOT an INT8 bit-exact model and NOT a
working SystemVerilog inference accelerator. Checkpoints stay outside Git.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from plantvision_data_gate import CLASS_SETS, LeafSample, select_safe_samples


class TinyLeafCNN(nn.Module):
    """Two-convolution prototype matching the shape of the planned RTL layers.

    The pilot uses 3x3 SAME-padded convolutions, 2x2 max pooling, global average
    pooling, and a fully connected classifier. Fixed-point requantization and
    external memory scheduling remain open design questions.
    """

    def __init__(self, num_classes: int) -> None:
        """Construct the prototype with 4 and 8 convolution channels."""
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(4, 8, kernel_size=3, padding=1)
        self.fc = nn.Linear(8, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class scores for RGB 32x32 input tensors."""
        features = torch.relu(self.conv1(images))
        features = nn.functional.max_pool2d(features, kernel_size=2, stride=2)
        features = torch.relu(self.conv2(features))
        features = features.mean(dim=(2, 3))
        return self.fc(features)


def load_tensors(
    pv_root: Path,
    rows: list[LeafSample],
    class_ids: dict[str, int],
) -> TensorDataset:
    """Decode and resize all selected original RGB images into immutable tensors.

    Args:
        pv_root: Read-only original PlantVillage directory.
        rows: Already-safe, grouped rows selected by the data gate.
        class_ids: Stable pilot-only integer mapping.

    Returns:
        Input tensors shaped [N, 3, 32, 32] and integer labels.

    Raises:
        OSError: If any image cannot be fully decoded.
    """
    images = []
    labels = []
    for row in rows:
        with Image.open(pv_root / row.relative_path) as source:
            image = source.convert("RGB")
            image = image.resize((32, 32), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32)
        images.append(np.transpose((array - 128.0) / 128.0, (2, 0, 1)))
        labels.append(class_ids[row.canonical_class])
    return TensorDataset(
        torch.from_numpy(np.stack(images)),
        torch.tensor(labels, dtype=torch.long),
    )


def evaluate(
    model: nn.Module,
    data: DataLoader,
    num_classes: int,
    device: torch.device,
) -> dict:
    """Measure validation accuracy, per-class F1 and the confusion matrix."""
    model.eval()
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.no_grad():
        for images, labels in data:
            logits = model(images.to(device))
            prediction = logits.argmax(dim=1).cpu().numpy()
            truth = labels.numpy()
            np.add.at(matrix, (truth, prediction), 1)
    result = {"confusion_matrix": matrix.tolist()}
    result["accuracy"] = float(matrix.trace() / matrix.sum())
    f1_by_class = []
    for index in range(num_classes):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        denom = 2 * tp + fp + fn
        f1_by_class.append(2 * tp / denom if denom else 0.0)
    result["macro_f1"] = float(np.mean(f1_by_class))
    result["f1_by_class"] = f1_by_class
    return result


def run_pilot(
    research_root: Path,
    class_set: str,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device_name: str,
) -> dict:
    """Train only on safe PlantVillage TRAIN groups and score internal validation.

    The validation data is derived from training's reserved leaf groups. No
    official TEST, PlantDoc dataset or unapproved mapping labels are used.
    This pilot does not claim quantified or RTL inference correctness.
    """
    if epochs < 1 or batch_size < 1 or not (0.0 < learning_rate < 1.0):
        raise ValueError("epochs/batch_size/learning_rate must be valid")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(device_name)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    train_rows, val_rows, gate = select_safe_samples(research_root, class_set, seed)
    class_names = list(CLASS_SETS[class_set])
    class_ids = {label: index for index, label in enumerate(class_names)}
    pv_root = research_root / "data" / "raw" / "plantvillage"
    start = time.perf_counter()
    train_data = load_tensors(pv_root, train_rows, class_ids)
    val_data = load_tensors(pv_root, val_rows, class_ids)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    model = TinyLeafCNN(len(class_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            x, y = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
        mean_loss = total_loss / len(train_data)
        losses.append(round(mean_loss, 6))
        print(f"EPOCH {epoch + 1}/{epochs}: train_loss={mean_loss:.6f}", flush=True)
    metrics = evaluate(model, val_loader, len(class_names), device)
    return {
        "status": "FLOAT32_PILOT_ONLY_NOT_QUANTIZED_NOT_RTL",
        "data_gate_status": gate["status"],
        "source": "PlantVillage COLOR TRAIN leaf-group-disjoint holdout",
        "class_set": class_set,
        "classes": class_names,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "device": str(device),
        "image_resolution": [32, 32],
        "model_channels": [4, 8],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_images": len(train_data),
        "validation_images": len(val_data),
        "train_loss_by_epoch": losses,
        "metrics_validation_only": metrics,
        "seconds": round(time.perf_counter() - start, 2),
        "plantdoc_test_used": False,
        "official_plantvillage_test_used_for_scoring": False,
        "int8_bit_exact": "NOT RUN",
        "rtl_verification": "NOT RUN",
        "data_gate_open": "Mapping/QA review, leaf-group gaps, and fixed-point policy still pending",
    }


def main() -> int:
    """Parse pilot parameters and print the measured result as structured JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--class-set", choices=CLASS_SETS, default="tomato2")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    result = run_pilot(
        args.research_root,
        args.class_set,
        args.seed,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.device,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


