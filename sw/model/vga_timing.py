"""Pixel-level 640x480 VGA timing reference for RTL waveform comparison.

Coordinates advance once per 25 MHz pixel enable, not on every edge of the
50 MHz master clock. Sync signals are active low (suffix _n); the model
intentionally does not produce RGB or classify images.
"""

from dataclasses import dataclass


PIXEL_CLOCK_HZ = 25_000_000
H_ACTIVE = 640
H_FRONT_PORCH = 16
H_SYNC_WIDTH = 96
H_BACK_PORCH = 48
V_ACTIVE = 480
V_FRONT_PORCH = 10
V_SYNC_WIDTH = 2
V_BACK_PORCH = 33
H_TOTAL = H_ACTIVE + H_FRONT_PORCH + H_SYNC_WIDTH + H_BACK_PORCH
V_TOTAL = V_ACTIVE + V_FRONT_PORCH + V_SYNC_WIDTH + V_BACK_PORCH


@dataclass(frozen=True)
class VgaSignals:
    """Expected output pins and coordinates at one VGA pixel tick.

    Attributes:
        x: Horizontal tick number in [0, 799].
        y: Vertical scan line in [0, 524].
        active_video: Whether x/y are inside the 640x480 visible region.
        hsync_n: Active-low horizontal sync pin.
        vsync_n: Active-low vertical sync pin.
        frame_start: Whether this tick is the top-left pixel of the frame.
    """

    x: int
    y: int
    active_video: bool
    hsync_n: bool
    vsync_n: bool
    frame_start: bool


def sample(x: int, y: int) -> VgaSignals:
    """Return the expected pins for a pixel-clock coordinate.

    Args:
        x: Pixel count within the complete line including porches.
        y: Line count within the complete frame including porches.

    Returns:
        VGA sync and visibility signals for the supplied coordinate.

    Raises:
        ValueError: If either counter is outside the 800x525 raster.
    """
    if not 0 <= x < H_TOTAL or not 0 <= y < V_TOTAL:
        raise ValueError(f"VGA coordinate out of range: x={x}, y={y}")

    hsync_start = H_ACTIVE + H_FRONT_PORCH
    vsync_start = V_ACTIVE + V_FRONT_PORCH
    return VgaSignals(
        x=x,
        y=y,
        active_video=x < H_ACTIVE and y < V_ACTIVE,
        hsync_n=not (hsync_start <= x < hsync_start + H_SYNC_WIDTH),
        vsync_n=not (vsync_start <= y < vsync_start + V_SYNC_WIDTH),
        frame_start=x == 0 and y == 0,
    )


def next_position(x: int, y: int) -> tuple[int, int]:
    """Advance the raster by exactly one pixel enable.

    Args:
        x: Current horizontal raster position.
        y: Current vertical raster position.

    Returns:
        Next (x, y) within the 800x525 raster, wrapping at frame end.

    Raises:
        ValueError: If input coordinates are out of range.
    """
    sample(x, y)
    if x + 1 < H_TOTAL:
        return x + 1, y
    return 0, (y + 1) % V_TOTAL


def frame_rate_hz() -> float:
    """Compute frame frequency for the exact 25 MHz pixel enable baseline."""
    return PIXEL_CLOCK_HZ / (H_TOTAL * V_TOTAL)
