"""Deterministic signed-INT8 CNN reference for proposed PlantVision RTL arithmetic.

Numeric contract (D1 CANDIDATE; NOT yet approved for synthesizeable RTL):
- RGB uint8 -> signed int8 by subtracting 128, exact input scale 1/128.
- Conv1/Conv2/FC signed INT8 weights, symmetric per-layer (zero point 0).
- Bias quantized to signed INT32 at input_scale * weight_scale.
- SAME convolution uses zero-point-0 padding; each MAC accumulates in INT32.
- Conv/ReLU are requantized using positive integer Q24 multiplier and
  round-half-up after ReLU (ties away from zero for nonnegative values),
  saturating to unsigned-positive range [0,127] represented as int8.
- MaxPool is integer max across 2x2; GAP uses round-half-up(sum/256).
- FC produces INT32 logits at a SINGLE shared scale; argmax breaks ties
  toward the smallest index. All scales/multipliers are learned/calibrated
  from PlantVillage TRAIN only; never from validation or PlantDoc TEST.

This is a bit-exact Python *candidate reference*, not proof that RTL exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch
from torch import nn

INPUT_SCALE = 1.0 / 128.0
WEIGHT_LIMIT = 127
ACTIVATION_LIMIT = 127
MULTIPLIER_SHIFT = 24
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
INT64_MAX = (1 << 63) - 1


@dataclass(frozen=True)
class QuantizedLayer:
    """Integer parameters for one conv or FC layer and its real-number scales."""

    weight: np.ndarray
    bias: np.ndarray
    weight_scale: float
    input_scale: float
    output_scale: float | None
    multiplier: int | None


@dataclass(frozen=True)
class QuantizedCNN:
    """Integer CNN parameters and the candidate activation scales."""

    conv1: QuantizedLayer
    conv2: QuantizedLayer
    fc: QuantizedLayer
    act1_scale: float
    act2_scale: float


def round_away_from_zero(values: np.ndarray | float) -> np.ndarray:
    """Round finite real numbers to nearest integer, resolving halves away from 0.

    The integer reference uses this for offline weight/bias preparation only;
    synthesizable inference uses INT32 additions, shifts and comparisons.
    """
    raw = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(raw)):
        raise ValueError("Nonfinite quantization input")
    return np.copysign(np.floor(np.abs(raw) + 0.5), raw).astype(np.int64)


def symmetric_weight_quantize(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return per-TENSOR signed INT8 weights and nonzero symmetric scale."""
    weight = np.asarray(weight, dtype=np.float64)
    maximum = float(np.max(np.abs(weight)))
    scale = maximum / WEIGHT_LIMIT if maximum > 0 else 1.0 / WEIGHT_LIMIT
    values = np.clip(round_away_from_zero(weight / scale), -127, 127).astype(np.int8)
    return values, scale


def quantize_layer(
    weight: np.ndarray, bias: np.ndarray, input_scale: float, output_scale: float | None
) -> QuantizedLayer:
    """Quantize weights/bias and an optional INT32-to-INT8 Q24 multiplier.

    Args:
        weight: Float weights in torch convolution [O,I,K,K] or FC [O,I] order.
        bias: Float biases in the matching output-channel order.
        input_scale: Input-activation real scale, strictly positive.
        output_scale: ReLU output scale, or None when FC logits stay INT32.

    Raises:
        ValueError: On invalid/nonrepresentable scales or bias integer overflow.
    """
    if not np.isfinite(input_scale) or input_scale <= 0:
        raise ValueError("input_scale must be finite and positive")
    if output_scale is not None and (not np.isfinite(output_scale) or output_scale <= 0):
        raise ValueError("output_scale must be finite and positive")
    weights, wscale = symmetric_weight_quantize(weight)
    biases = round_away_from_zero(np.asarray(bias, dtype=np.float64) / (input_scale * wscale))
    if np.any(biases < INT32_MIN) or np.any(biases > INT32_MAX):
        raise ValueError("INT32 bias overflow")
    multiplier = None
    if output_scale is not None:
        ratio = input_scale * wscale / output_scale
        multiplier = int(round_away_from_zero(ratio * (1 << MULTIPLIER_SHIFT)))
        if multiplier <= 0 or multiplier > INT32_MAX:
            raise ValueError("Cannot represent requantization as positive signed Q24 multiplier")
    return QuantizedLayer(
        weight=weights, bias=biases.astype(np.int32), weight_scale=wscale,
        input_scale=input_scale, output_scale=output_scale, multiplier=multiplier,
    )


def quantize_image(images: np.ndarray) -> np.ndarray:
    """Encode normalized RGB images to exact signed INT8 centered pixels.

    The pilot's preprocessing represents (uint8_pixel - 128) / 128. Thus all
    inputs map exactly onto an integer in [-128,127] with no rounding loss.
    """
    images = np.asarray(images, dtype=np.float64)
    candidate = round_away_from_zero(images / INPUT_SCALE)
    if np.any(candidate < -128) or np.any(candidate > 127):
        raise ValueError("Input is not representable as centered uint8 pixels")
    return candidate.astype(np.int8)


def assert_int32(values: np.ndarray) -> np.ndarray:
    """Reject accumulator overflow instead of hiding wraparound in numpy."""
    if np.any(values < INT32_MIN) or np.any(values > INT32_MAX):
        raise OverflowError("Signed INT32 accumulator overflow")
    return values.astype(np.int32)


def convolution_accumulate(x: np.ndarray, layer: QuantizedLayer) -> np.ndarray:
    """Compute SAME-padded 3x3 convolution MAC plus bias in signed INT32.

    Zero padding means integer zero (real 0), compatible with the symmetric
    signed input zero point; no pooling/requantization occurs in this function.
    """
    if x.dtype != np.int8 or x.ndim != 4:
        raise ValueError("Convolution input must be NCHW signed INT8")
    if layer.weight.dtype != np.int8 or layer.weight.ndim != 4:
        raise ValueError("Convolution weights must be OIHW signed INT8")
    if x.shape[1] != layer.weight.shape[1] or layer.weight.shape[2:] != (3, 3):
        raise ValueError("Channel/kernel dimensions do not match")
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    windows = sliding_window_view(padded, (3, 3), axis=(2, 3))
    # Tensor contraction is purely integer; it is NOT a float CNN shortcut.
    totals = np.tensordot(
        windows.astype(np.int64), layer.weight.astype(np.int64),
        axes=([1, 4, 5], [1, 2, 3]),
    ).transpose(0, 3, 1, 2)
    totals += layer.bias.astype(np.int64)[None, :, None, None]
    return assert_int32(totals)


def requantized_relu(accumulator: np.ndarray, multiplier: int) -> np.ndarray:
    """Compute max(0, acc), Q24 round-half-up, then saturate to 0..127.

    The exact RTL expression for a nonnegative accumulator is
    (acc * multiplier + (1 << 23)) >> 24, followed by clamp to 127.
    """
    if multiplier <= 0 or multiplier > INT32_MAX:
        raise ValueError("Multiplier outside positive signed INT32 range")
    accum = np.asarray(accumulator, dtype=np.int64)
    positive = np.maximum(accum, 0)
    if positive.size and int(positive.max()) > (INT64_MAX - (1 << 23)) // multiplier:
        raise OverflowError("INT64 intermediate cannot represent requantized product")
    rounded = (positive * multiplier + (1 << (MULTIPLIER_SHIFT - 1))) >> MULTIPLIER_SHIFT
    return np.minimum(rounded, ACTIVATION_LIMIT).astype(np.int8)


def maxpool2x2(x: np.ndarray) -> np.ndarray:
    """Apply 2x2 stride-2 signed INT8 max pooling to even spatial dimensions."""
    if x.ndim != 4 or x.dtype != np.int8 or x.shape[2] % 2 or x.shape[3] % 2:
        raise ValueError("MaxPool requires even H/W and signed INT8 NCHW")
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def gap_round_half_up(x: np.ndarray) -> np.ndarray:
    """Average nonnegative INT8 spatial activations with integer half-up rounding.

    For a 16x16 plane: (sum + 128) // 256. Uses a general area denominator
    for synthetic reference unit tests, while planned RTL assumes 16x16.
    """
    if x.dtype != np.int8 or x.ndim != 4 or np.any(x < 0):
        raise ValueError("GAP expects nonnegative signed INT8 feature maps")
    area = x.shape[2] * x.shape[3]
    total = x.astype(np.int64).sum(axis=(2, 3))
    return ((total + area // 2) // area).astype(np.int8)


def fully_connected_accumulate(gap: np.ndarray, layer: QuantizedLayer) -> np.ndarray:
    """Accumulate FC logits on one common signed INT32 score scale."""
    if gap.dtype != np.int8 or gap.ndim != 2:
        raise ValueError("FC input must be NC signed INT8")
    if layer.weight.dtype != np.int8 or layer.weight.ndim != 2:
        raise ValueError("FC weights must be OI signed INT8")
    if gap.shape[1] != layer.weight.shape[1]:
        raise ValueError("FC in_features does not match GAP channels")
    logits = gap.astype(np.int64) @ layer.weight.astype(np.int64).T
    logits += layer.bias.astype(np.int64)[None, :]
    return assert_int32(logits)


def calibrate_and_quantize(model: nn.Module, training_images: torch.Tensor, batch_size: int = 64) -> QuantizedCNN:
    """Calibrate activation scales using ONLY approved training images.

    The calling experiment guarantees that training_images originate solely
    from the leaf-group-safe PlantVillage COLOR TRAIN selection. No validation
    or PlantDoc official TEST tensors may be passed into this function.
    """
    model.eval()
    max1, max2 = 0.0, 0.0
    with torch.no_grad():
        for images in training_images.split(batch_size):
            first = torch.relu(model.conv1(images))
            second = torch.relu(model.conv2(nn.functional.max_pool2d(first, kernel_size=2)))
            max1 = max(max1, float(first.max()))
            max2 = max(max2, float(second.max()))
    s1 = max(max1 / ACTIVATION_LIMIT, 1.0e-12)
    s2 = max(max2 / ACTIVATION_LIMIT, 1.0e-12)

    def q(layer: nn.Module, input_scale: float, output_scale: float | None) -> QuantizedLayer:
        """Extract CPU floating weights and quantize an individual PyTorch layer."""
        weights = layer.weight.detach().cpu().numpy()
        biases = layer.bias.detach().cpu().numpy()
        return quantize_layer(weights, biases, input_scale, output_scale)

    return QuantizedCNN(
        conv1=q(model.conv1, INPUT_SCALE, s1),
        conv2=q(model.conv2, s1, s2),
        fc=q(model.fc, s2, None),
        act1_scale=s1, act2_scale=s2,
    )


def predict_int8(images: np.ndarray, quantized: QuantizedCNN) -> tuple[np.ndarray, np.ndarray]:
    """Return per-class INT32 logits and predicted class IDs for NCHW images.

    All inference calculations are integer operations after the image array
    is encoded; the Python float scales are used only before inference to
    prepare the integer weights, biases and requantization multipliers.
    """
    if np.asarray(images).ndim != 4:
        raise ValueError("Input images must be 4D NCHW")
    x = quantize_image(images)
    a1 = requantized_relu(convolution_accumulate(x, quantized.conv1), quantized.conv1.multiplier)
    pooled = maxpool2x2(a1)
    a2 = requantized_relu(convolution_accumulate(pooled, quantized.conv2), quantized.conv2.multiplier)
    gap = gap_round_half_up(a2)
    logits = fully_connected_accumulate(gap, quantized.fc)
    return logits, np.argmax(logits, axis=1)


def export_local_rom(quantized: QuantizedCNN, output_dir: str | Path) -> dict:
    """Export signed 2's-complement .mem words and a local integer-model manifest.

    This is an explicit local export for future $readmemh hardware testing.
    It refuses to write inside a Git checkout (avoiding accidental commits)
    and never accesses or writes any source dataset. Weight dimensions follow
    PyTorch OIHW (convolution) and OI (FC), flattened in C order.

    Args:
        quantized: Calibrated TRAIN-only integer network.
        output_dir: Explicit local directory outside any Git repository.

    Returns:
        File inventory and decimal scales/multipliers. The generated weights
        and manifest are private local artifacts, never source-controlled.
    """
    import json

    dest = Path(output_dir).expanduser().resolve()
    if any((folder / ".git").exists() for folder in (dest, *dest.parents)):
        raise ValueError("Refusing to export generated weights inside a Git checkout")
    dest.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict] = {}
    for name, layer in (("conv1", quantized.conv1), ("conv2", quantized.conv2), ("fc", quantized.fc)):
        for kind, values, bits in (("weight", layer.weight, 8), ("bias", layer.bias, 32)):
            filename = f"{name}_{kind}.mem"
            mask = (1 << bits) - 1
            width = bits // 4
            text = "\n".join(f"{int(x) & mask:0{width}X}" for x in values.flat) + "\n"
            (dest / filename).write_text(text, encoding="ascii")
            entries[filename] = {
                "shape": list(values.shape),
                "dtype": str(values.dtype),
                "word_bits": bits,
                "flatten_order": "C/PyTorch OIHW (conv), OI (FC)",
                "word_count": values.size,
            }
        entries[name] = {
            "input_scale": layer.input_scale,
            "weight_scale": layer.weight_scale,
            "output_scale": layer.output_scale,
            "multiplier_q24": layer.multiplier,
        }
    manifest = {
        "status": "LOCAL_GENERATED_PARAMETERS_NOT_TO_COMMIT",
        "input_scale": INPUT_SCALE,
        "input_zero_point": 0,
        "shift": MULTIPLIER_SHIFT,
        "output_logit_scale": quantized.fc.input_scale * quantized.fc.weight_scale,
        "entries": entries,
    }
    (dest / "int8_contract_local.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
