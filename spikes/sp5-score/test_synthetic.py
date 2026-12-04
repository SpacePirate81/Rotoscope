"""The synthetic clip's truth is exact. These checks do not run SAM."""

from __future__ import annotations

import unittest

import numpy as np

from synthetic import (
    A_TOP,
    BAR_X0,
    BAR_X1,
    HEIGHT,
    N_FRAMES,
    WIDTH,
    all_truth,
    hidden_intervals,
    interior_points,
    object_mask,
    render_frame,
)


class SyntheticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = all_truth()

    def test_length_and_two_hidden_intervals(self):
        self.assertEqual(len(self.truth), N_FRAMES)
        labels = [row["1"]["label"] for row in self.truth]
        intervals = hidden_intervals(labels)
        self.assertEqual([end - start + 1 for start, end in intervals], [20, 8])
        for start, end in intervals:
            self.assertGreater(start, 0)
            self.assertLess(end, N_FRAMES - 1)
            self.assertEqual(self.truth[start - 1]["1"]["label"], "partial")
            self.assertEqual(self.truth[end + 1]["1"]["label"], "partial")
        gap = [row["1"]["label"] for row in self.truth[intervals[0][1] + 1 : intervals[1][0]]]
        self.assertIn("visible", gap)

    def test_hidden_means_zero_visible_pixels(self):
        for row in self.truth:
            if row["1"]["label"] == "hidden":
                self.assertEqual(row["1"]["visible_fraction"], 0.0)
            if row["1"]["label"] == "visible":
                self.assertGreaterEqual(row["1"]["visible_fraction"], 0.95)

    def test_control_track_is_never_covered(self):
        labels = {row["2"]["label"] for row in self.truth}
        self.assertEqual(labels, {"visible"})
        for row in self.truth:
            self.assertEqual(row["2"]["visible_fraction"], 1.0)
            self.assertGreaterEqual(row["2"]["left"], BAR_X1)
            self.assertLess(row["2"]["left"] + 150, WIDTH)

    def test_points_sit_on_visible_object_pixels(self):
        frame0 = self.truth[0]
        self.assertEqual(frame0["1"]["label"], "visible")
        image = render_frame(0, frame0)
        self.assertEqual(image.shape, (HEIGHT, WIDTH, 3))
        for track in ("1", "2"):
            mask = object_mask(track, frame0)
            points = interior_points(mask, 3)
            self.assertEqual(len(points), 3)
            for x, y in points:
                self.assertTrue(mask[y, x])
                self.assertTrue(BAR_X0 > x or x >= BAR_X1 or track == "2")
        # The bar is painted over the objects.
        self.assertTrue(np.all(image[:, BAR_X0:BAR_X1] == (72, 54, 36)))
        self.assertEqual(frame0["1"]["top"], A_TOP)


if __name__ == "__main__":
    unittest.main()
