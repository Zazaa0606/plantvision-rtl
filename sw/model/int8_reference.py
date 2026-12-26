"""RTL-oriented symmetric INT8 / INT32 arithmetic for the tiny leaf CNN.

This is an executable integer golden reference, not synthesizable RTL.
The only floating-point operations in the integer path are offline
weight/activation calibration and exact-value im2col index movement.
All MAC accumulations, bias additions, GAP and requantization are integer.

Numerical contract (candidate, not frozen):
- raw RGB uint8 is centered by x_int8 = pixel_uint8 - 128, input scale 1/128
- signed symmetric weight INT8, -127..127, one scale per layer
- signed bias INT32 = round_half_away(bias / (input_scale * weight_scale))
- convolution MAC and bias in signed INT64 for reference, checked INT32 bounds
- ReLU precedes unsigned-nonnegative activation INT8 requantization
- activation scale is max train-only floating-point ReLU / 127
- fixed requant multiplier round_half_away((s_input*s_w/s_output)*2**24)
- signed round-half-away-from-zero for integer shift and GAP division
- saturate activations to [0,127]; GAP output INT8
- final FC accumulates INT32 and compares raw score, with shared weight
  scale across all classes (no per-class rescale before argmax).

Training, PlantDoc test evaluation and FPGA/RTL verification are separate gates.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


SHIFT = 24
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def round_half_away(x: torch.Tensor) -> torch.Tensor:
    """Round finite floating-point values to nearest, with ties away from zero.

    This is exclusively for offline parameter conversion and calibration.
    """
    return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)


def rounded_divide(x: torch.Tensor, denominator: int) -> torch.Tensor:
    """Divide signed integer tensor by a positive integer with ties away.

    Args:
        x: Integer-valued tensor (normally int64).
        denominator: Strictly positive integer divisor.

    Returns:
        Integer tensor with same dtype as input.

    Raises:
        ValueError: On an invalid divisor.
    """
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    magnitude = (x.abs() + denominator // 2) // denominator
    return torch.where(x < 0, -magnitude, magnitude)


def checked_int32(x: torch.Tensor) -> torch.Tensor:
    """Require an integer tensor to fit in signed INT32 with no silent wrap."""
    if x.numel() and (int(x.min()) < INT32_MIN or int(x.max()) > INT32_MAX):
        raise OverflowError("INT32 accumulator overflow")
    return x


def _ordered_mac(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Compute [batch, output, position] with the RTL's bias-first MAC order.

    Inputs are [batch, tap, position], weights [output, tap], bias [output].
    Keep batches and positions vectorized but check each INT32 prefix before
    later products can cancel it. Products of signed bytes fit in INT64.
    """
    if weights.shape[1] != inputs.shape[1] or weights.shape[0] != bias.numel():
        raise ValueError("MAC shape mismatch")
    acc = checked_int32(bias).to(torch.int64).reshape(1, -1, 1)
    for tap in range(inputs.shape[1]):
        product = inputs[:, tap:tap + 1, :] * weights[None, :, tap, None]
        acc = checked_int32(acc + product)
    return acc


def symmetric_weight(weight: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Offline quantize a tensor using one symmetric positive scale."""
    magnitude = float(weight.detach().abs().max().item())
    scale = max(magnitude / 127.0, 1e-12)
    q = round_half_away(weight.detach().to(torch.float64) / scale)
    return q.clamp(-127, 127).to(torch.int64).cpu(), scale


def activation_scale(max_train_relu: float) -> float:
    """Return fixed activation scale calibrated exclusively from train data."""
    if not (0 <= max_train_relu < float("inf")):
        raise ValueError("Invalid train activation maximum")
    return max(float(max_train_relu) / 127.0, 1e-12)


@dataclass(frozen=True)
class QuantizedConv:
    """Quantized convolution weights, bias and fixed-point output multiplier.

    Attributes:
        weights: [out_channels,in_channels,3,3] signed INT8 values in int64 storage.
        bias: Per-output signed INT32 integer bias in int64 storage.
        multiplier: Positive integer representing input_scale*weight_scale/output_scale.
        output_scale: Float-only reference scale, never used in integer inference.
    """

    weights: torch.Tensor
    bias: torch.Tensor
    multiplier: int
    output_scale: float


@dataclass(frozen=True)
class QuantizedFC:
    """Integer fully-connected classifier with a common weight scale."""

    weights: torch.Tensor
    bias: torch.Tensor
    score_scale: float


@dataclass(frozen=True)
class QuantizedTinyCNN:
    """Immutable runtime integer network with a float-only scale manifest."""

    conv1: QuantizedConv
    conv2: QuantizedConv
    fc: QuantizedFC


def quantize_conv(
    module: nn.Conv2d, input_scale: float, output_scale: float
) -> QuantizedConv:
    """Quantize a 3x3 convolution using a Q24 integer output multiplier."""
    if module.kernel_size != (3, 3) or module.padding != (1, 1):
        raise ValueError("Only stride-1 same-padded 3x3 conv supported")
    qw, scale = symmetric_weight(module.weight)
    raw_bias = module.bias.detach().to(torch.float64).cpu()
    bias = round_half_away(raw_bias / (input_scale * scale)).to(torch.int64)
    checked_int32(bias)
    multiplier = int(
        round_half_away(torch.tensor(input_scale * scale / output_scale * (1 << SHIFT),
                                     dtype=torch.float64)).item()
    )
    if not 0 < multiplier <= INT32_MAX:
        raise ValueError("Q24 multiplier must fit positive signed INT32")
    return QuantizedConv(qw, bias, multiplier, output_scale)


def quantize_fc(module: nn.Linear, input_scale: float) -> QuantizedFC:
    """Convert the final classifier to common-scale signed integer logits."""
    qw, weight_scale = symmetric_weight(module.weight)
    score_scale = input_scale * weight_scale
    bias = round_half_away(
        module.bias.detach().to(torch.float64).cpu() / score_scale
    ).to(torch.int64)
    checked_int32(bias)
    return QuantizedFC(qw, bias, score_scale)


def calibrate_train_only(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
) -> QuantizedTinyCNN:
    """Calibrate both activation ranges using training images only.

    The caller must provide the Data Gate's TRAIN loader, never its validation
    or any official TEST source. This function does not update the FP32 model.
    """
    model.eval()
    a1_max = 0.0
    a2_max = 0.0
    with torch.no_grad():
        for images, _ in train_loader:
            a1 = torch.relu(model.conv1(images))
            a2 = torch.relu(model.conv2(F.max_pool2d(a1, 2)))
            a1_max = max(a1_max, float(a1.max()))
            a2_max = max(a2_max, float(a2.max()))
    s1 = activation_scale(a1_max)
    s2 = activation_scale(a2_max)
    qconv1 = quantize_conv(model.conv1, 1.0 / 128.0, s1)
    qconv2 = quantize_conv(model.conv2, s1, s2)
    qfc = quantize_fc(model.fc, s2)
    return QuantizedTinyCNN(qconv1, qconv2, qfc)


def integer_conv_relu(inputs: torch.Tensor, layer: QuantizedConv) -> torch.Tensor:
    """Compute signed integer 3x3 conv + bias + ReLU + Q24 requantization.

    Integer MAC is performed in int64 solely to detect 32-bit overflow.
    Reject activations outside signed INT8 so F.unfold's float32-only indexing
    is exact for every activation. Q24 multiplier is restricted to positive
    signed INT32, which makes INT32 accumulator times multiplier fit INT64.
    """
    if inputs.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("Expected signed integer activation tensor")
    if inputs.ndim != 4 or inputs.shape[1] != layer.weights.shape[1]:
        raise ValueError("Input channels do not match weights")
    if not 0 < layer.multiplier <= INT32_MAX:
        raise ValueError("Q24 multiplier must fit positive signed INT32")
    if inputs.numel() and (int(inputs.min()) < -128 or int(inputs.max()) > 127):
        raise ValueError("Activation value must fit signed INT8 for exact unfold")
    if layer.weights.numel() and (
        int(layer.weights.min()) < -127 or int(layer.weights.max()) > 127
    ):
        raise ValueError("Weight value must fit symmetric signed INT8")
    n, _, height, width = inputs.shape
    patches = F.unfold(inputs.to(torch.float32), kernel_size=3, padding=1).to(torch.int64)
    weights = layer.weights.reshape(layer.weights.shape[0], -1)
    acc = _ordered_mac(patches, weights, layer.bias)
    positive = torch.clamp(acc, min=0)
    # With both terms bounded by INT32_MAX, their product fits signed INT64.
    requant = rounded_divide(positive * layer.multiplier, 1 << SHIFT)
    return requant.clamp(0, 127).reshape(n, weights.shape[0], height, width).to(torch.int64)


def integer_predict(
    network: QuantizedTinyCNN, normalized_rgb: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the complete tiny CNN using integer arithmetic after RGB centering.

    Args:
        network: Immutable quantized weights/scales from train-only calibration.
        normalized_rgb: FP32 tensors with exact (uint8-128)/128 values.

    Returns:
        (class IDs, raw signed classifier scores), both int64 tensors.

    Raises:
        ValueError: If inputs do not encode exact centered RGB8 pixels.
        OverflowError: When accumulation would overflow signed INT32.
    """
    scaled = normalized_rgb.to(torch.float64) * 128.0
    centered = round_half_away(scaled)
    if not torch.all(torch.abs(scaled - centered) < 1e-5):
        raise ValueError("Input must encode exact centered RGB8 values")
    if torch.any(centered < -128) or torch.any(centered > 127):
        raise ValueError("Centered RGB input outside INT8 range")
    qinput = centered.to(torch.int64)
    a1 = integer_conv_relu(qinput, network.conv1)
    n, c, h, w = a1.shape
    if h % 2 or w % 2:
        raise ValueError("Pooling requires even spatial dimensions")
    pooled = a1.reshape(n, c, h // 2, 2, w // 2, 2).amax(dim=(3, 5))
    a2 = integer_conv_relu(pooled, network.conv2)
    sums = a2.sum(dim=(2, 3))
    gap = rounded_divide(sums, a2.shape[2] * a2.shape[3]).clamp(0, 127)
    scores = _ordered_mac(gap.unsqueeze(-1), network.fc.weights, network.fc.bias).squeeze(-1)
    return scores.argmax(dim=1), scores
