"""Unit tests for frame_metrics on hand-made masks."""

from __future__ import annotations

import math
import unittest

import numpy as np

from frame_metrics import frame_metrics


def _block(size, x0, y0, x1, y1, inside=8.0, outside=-8.0):
    logits = np.full((size, size), outside, dtype=np.float64)
    logits[y0:y1, x0:x1] = inside
    return logits


class FrameMetricsTest(unittest.TestCase):
    def test_known_area_iou_and_centroid(self):
        first = _block(6, 1, 1, 4, 4)
        second = _block(6, 2, 1, 5, 4)
        opening = frame_metrics(first, None, 2.5)
        self.assertEqual(opening["area_px"], 9)
        self.assertAlmostEqual(opening["area_share"], 9 / 36)
        self.assertIsNone(opening["area_change"])
        self.assertIsNone(opening["iou_prev"])
        self.assertIsNone(opening["centroid_shift_px"])
        self.assertFalse(opening["empty"])
        self.assertEqual(opening["object_score"], 2.5)
        self.assertAlmostEqual(opening["centroid_x"], 2.0)
        self.assertAlmostEqual(opening["centroid_y"], 2.0)

        nxt = frame_metrics(second, first > 0, -1.0)
        self.assertEqual(nxt["area_px"], 9)
        self.assertAlmostEqual(nxt["area_change"], 0.0)
        self.assertAlmostEqual(nxt["iou_prev"], 0.5)
        self.assertAlmostEqual(nxt["centroid_x"], 3.0)
        self.assertAlmostEqual(nxt["centroid_y"], 2.0)
        self.assertAlmostEqual(nxt["centroid_shift_px"], 1.0)
        self.assertEqual(nxt["object_score"], -1.0)

    def test_edge_certainty_is_near_one_when_the_logit_is_sure(self):
        logits = _block(5, 1, 1, 4, 4, inside=8.0, outside=-8.0)
        metrics = frame_metrics(logits, None, 1.0)
        expected = abs(2.0 / (1.0 + math.exp(-8.0)) - 1.0)
        self.assertAlmostEqual(metrics["edge_certainty"], expected, places=6)

    def test_empty_mask(self):
        logits = np.full((4, 4), -3.0)
        previous = np.zeros((4, 4), dtype=bool)
        metrics = frame_metrics(logits, previous, 0.0)
        self.assertTrue(metrics["empty"])
        self.assertEqual(metrics["area_px"], 0)
        self.assertIsNone(metrics["area_change"])
        self.assertEqual(metrics["iou_prev"], 1.0)
        self.assertIsNone(metrics["centroid_shift_px"])
        self.assertIsNone(metrics["edge_certainty"])

    def test_one_empty_mask_has_zero_iou(self):
        current = _block(4, 0, 0, 2, 2)
        previous = np.zeros((4, 4), dtype=bool)
        metrics = frame_metrics(current, previous, None)
        self.assertEqual(metrics["iou_prev"], 0.0)
        self.assertIsNone(metrics["area_change"])
        self.assertIsNone(metrics["object_score"])


if __name__ == "__main__":
    unittest.main()
