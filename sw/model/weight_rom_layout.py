"""Candidate ROM/BRAM word layout for PlantVision's INT8 CNN accelerator.

One two's-complement hexadecimal word per line, without prefixes. All
generated .mem files are local build products, never committed to the repo.

Tensor addressing is channel-major (CHW) for activations and
[output_channel][input_channel][kernel_y][kernel_x] for CNN weights.
The format is a D1/D2 candidate until the team reviews memory timing.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np


def signed_word_hex(value: int, bits: int) -> str:
    """Encode a signed integer as fixed-width two's-complement lowercase hex.

    Args:
        value: Integer to encode.
        bits: Word width; an integer multiple of 8.

    Raises:
        ValueError: If value does not fit or bits is invalid.
    """
    if bits < 8 or bits % 8:
        raise ValueError("Word width must be an 8-bit multiple")
    if not -(1 << (bits - 1)) <= value < (1 << (bits - 1)):
        raise ValueError(f"Signed {bits}-bit value out of range: {value}")
    return f"{value & ((1 << bits) - 1):0{bits // 4}x}"


def activation_address(channel: int, y: int, x: int, height: int, width: int, channels: int) -> int:
    """Return CHW activation address with explicit bounds verification."""
    if not (0 <= channel < channels and 0 <= y < height and 0 <= x < width):
        raise IndexError("Invalid CHW activation coordinate")
    return (channel * height + y) * width + x


def convolution_weight_address(
    out_channel: int, in_channel: int, ky: int, kx: int,
    input_channels: int, output_channels: int, kernel: int = 3,
) -> int:
    """Return flatten index for [out][in][kernel_y][kernel_x] weights."""
    if not (
        0 <= out_channel < output_channels
        and 0 <= in_channel < input_channels
        and 0 <= ky < kernel
        and 0 <= kx < kernel
    ):
        raise IndexError("Invalid convolution weight coordinate")
    return ((out_channel * input_channels + in_channel) * kernel + ky) * kernel + kx


def rgb_image_to_centered_chw(image: np.ndarray) -> list[int]:
    """Convert a synthetic or approved uint8 RGB image to centered CHW INT8.

    Args:
        image: Shape [32,32,3], uint8, channel order R,G,B.

    Returns:
        3072 signed byte words, channels in R then G then B order.

    Raises:
        ValueError: If image resolution, dtype or channels are unexpected.
    """
    if image.shape != (32, 32, 3) or image.dtype != np.uint8:
        raise ValueError("Expect exact RGB uint8 [32,32,3] array")
    centered = image.transpose((2, 0, 1)).astype(np.int16) - 128
    return centered.reshape(-1).astype(np.int64).tolist()


def flatten_int_tensor(values: object) -> list[int]:
    """Flatten an integer tensor in native row-major order, rejecting floats."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise TypeError("ROM values must already be integer-quantized")
    return array.astype(np.int64).reshape(-1).tolist()


def encode_words(values: Iterable[int], bits: int) -> str:
    """Build a newline-terminated one-hex-word-per-line ROM image."""
    return "\n".join(signed_word_hex(int(x), bits) for x in values) + "\n"


def build_rom_images(network: object) -> dict[str, str]:
    """Serialize quantized Conv1/Conv2/FC coefficients and Q24 multipliers.

    Numeric quantization must already have happened on train-only data.
    This function never writes files or operates on test images.
    """
    result = {}
    for name in ("conv1", "conv2", "fc"):
        layer = getattr(network, name)
        result[f"{name}_w8.mem"] = encode_words(flatten_int_tensor(layer.weights), 8)
        result[f"{name}_b32.mem"] = encode_words(flatten_int_tensor(layer.bias), 32)
    result["conv_q24_m32.mem"] = encode_words(
        [int(network.conv1.multiplier), int(network.conv2.multiplier)], 32
    )
    return result


def write_rom_images(images: dict[str, str], destination: Path, repository_root: Path) -> None:
    """Write generated memory words only outside the PlantVision checkout.

    Args:
        images: Dictionary of generated ROM filenames to hex text.
        destination: User-chosen build directory outside tracked repository.
        repository_root: PlantVision checkout to protect against accidental commits.

    Raises:
        ValueError: If destination is inside the repository or names are invalid.
    """
    target = Path(destination).resolve()
    repo = Path(repository_root).resolve()
    if target == repo or repo in target.parents:
        raise ValueError("Generated model weights must remain outside Git checkout")
    for name in images:
        if Path(name).name != name or not name.endswith(".mem"):
            raise ValueError("Invalid generated ROM filename")
    target.mkdir(parents=True, exist_ok=True)
    for name, content in images.items():
        (target / name).write_text(content, encoding="ascii")
