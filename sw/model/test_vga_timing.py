"""Unit tests for the Python VGA timing reference, not RTL acceptance tests."""

import unittest

from vga_timing import (
    H_TOTAL,
    V_TOTAL,
    frame_rate_hz,
    next_position,
    sample,
)


class VgaTimingReferenceTests(unittest.TestCase):
    """Check VGA timing contracts before they are used to validate RTL."""

    def test_horizontal_visible_front_sync_back_boundaries(self) -> None:
        """Verify the active region and exact 96-pixel negative H sync pulse."""
        self.assertTrue(sample(639, 0).active_video)
        self.assertFalse(sample(640, 0).active_video)
        self.assertTrue(sample(655, 0).hsync_n)
        self.assertFalse(sample(656, 0).hsync_n)
        self.assertFalse(sample(751, 0).hsync_n)
        self.assertTrue(sample(752, 0).hsync_n)
        self.assertTrue(sample(799, 0).hsync_n)

    def test_vertical_visible_front_sync_back_boundaries(self) -> None:
        """Verify the exact two-line negative V sync pulse."""
        self.assertTrue(sample(0, 479).active_video)
        self.assertFalse(sample(0, 480).active_video)
        self.assertTrue(sample(0, 489).vsync_n)
        self.assertFalse(sample(0, 490).vsync_n)
        self.assertFalse(sample(799, 491).vsync_n)
        self.assertTrue(sample(0, 492).vsync_n)

    def test_raster_wraps_correctly(self) -> None:
        """Ensure each line and complete frame rolls over at the correct tick."""
        self.assertEqual(next_position(0, 0), (1, 0))
        self.assertEqual(next_position(799, 0), (0, 1))
        self.assertEqual(next_position(799, 524), (0, 0))
        self.assertTrue(sample(0, 0).frame_start)
        self.assertFalse(sample(1, 0).frame_start)

    def test_full_frame_pixel_and_sync_counts(self) -> None:
        """Measure active video, H sync and V sync ticks over one complete frame."""
        visible = hsync_low = vsync_low = 0
        for y in range(V_TOTAL):
            for x in range(H_TOTAL):
                pins = sample(x, y)
                visible += pins.active_video
                hsync_low += not pins.hsync_n
                vsync_low += not pins.vsync_n
        self.assertEqual(visible, 640 * 480)
        self.assertEqual(hsync_low, 96 * 525)
        self.assertEqual(vsync_low, 2 * 800)
        self.assertEqual(H_TOTAL * V_TOTAL, 420_000)

    def test_rejects_invalid_coordinates(self) -> None:
        """Prevent out-of-range counter values from silently wrapping."""
        for x, y in [(-1, 0), (800, 0), (0, -1), (0, 525)]:
            with self.subTest(x=x, y=y):
                with self.assertRaises(ValueError):
                    sample(x, y)
                with self.assertRaises(ValueError):
                    next_position(x, y)

    def test_frame_rate_is_baseline_25mhz(self) -> None:
        """Document the 59.52 Hz result of a nominal 25 MHz pixel clock."""
        self.assertAlmostEqual(frame_rate_hz(), 59.5238095238, places=8)


if __name__ == "__main__":
    unittest.main()
