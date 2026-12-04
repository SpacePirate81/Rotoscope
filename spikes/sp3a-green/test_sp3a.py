"""Unit tests for the SP3a spike. They do not encode the 1080p run."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from common import GREEN, ROOT, die, euclidean_to_green, g_excess, in_band, load_png, save_png
from composite import composite, equality_counts
from encode import VARIANTS, decode_command, encode_command, smoke
from make_source import feather_mask, gaussian_blur, gaussian_kernel
from measure import blank_row, choose_variant, filled_shape, percentile_from_hist, recommend
from scene import COLOR_NAMES, LINES, SKIN, TEXT, WHITE, anchor, crop_boxes, render_frame


class FailureTests(unittest.TestCase):
    def test_die_exits_nonzero(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            die("Something broke.", "ValueError: bad")
        self.assertEqual(caught.exception.code, 1)


class MathTests(unittest.TestCase):
    def test_g_excess(self) -> None:
        image = np.array([[[10, 30, 20]]], dtype=np.uint8)
        self.assertAlmostEqual(float(g_excess(image)[0, 0]), 15.0)

    def test_distance_to_green(self) -> None:
        pixels = np.array([[0, 255, 0], [0, 255, 3]], dtype=np.uint8)
        distances = euclidean_to_green(pixels)
        self.assertAlmostEqual(float(distances[0]), 0.0)
        self.assertAlmostEqual(float(distances[1]), 3.0)

    def test_band_edges(self) -> None:
        distance = np.array([0.49, 0.5, 1.49, 1.5, 2.0])
        self.assertFalse(bool(in_band(distance, 1)[0]))
        self.assertTrue(bool(in_band(distance, 1)[1]))
        self.assertTrue(bool(in_band(distance, 1)[2]))
        self.assertFalse(bool(in_band(distance, 1)[3]))
        self.assertTrue(bool(in_band(distance, 2)[4]))

    def test_percentile_matches_numpy(self) -> None:
        values = np.random.default_rng(0).integers(0, 30, size=5000)
        hist = np.bincount(values, minlength=256)
        for quantile in (50, 95, 99):
            got = percentile_from_hist(hist, quantile)
            expected = float(np.percentile(values, quantile, method="linear"))
            self.assertAlmostEqual(got, expected, places=6)

    def test_csv_row_has_no_blank_cells(self) -> None:
        row = blank_row()
        self.assertTrue(all(cell != "" for cell in row.values()))


class CompositeTests(unittest.TestCase):
    def test_hard_composite_is_exact(self) -> None:
        source = np.zeros((4, 4, 3), dtype=np.uint8)
        source[..., 0] = 200
        source[..., 1] = 30
        source[..., 2] = 30
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[1:3, 1:3] = 255
        output = composite(source, mask)
        self.assertEqual(equality_counts(source, mask, output), (0, 0))
        self.assertTrue(np.array_equal(output[0, 0], np.array([0, 255, 0], dtype=np.uint8)))

    def test_mismatch_is_counted(self) -> None:
        source = np.zeros((2, 2, 3), dtype=np.uint8)
        source[..., 1] = 10
        mask = np.full((2, 2), 255, dtype=np.uint8)
        output = composite(source, mask)
        output[0, 0] = (1, 2, 3)
        opaque, green = equality_counts(source, mask, output)
        self.assertEqual(opaque, 1)
        self.assertEqual(green, 0)

    def test_fractional_blend_uses_the_stated_formula(self) -> None:
        source = np.zeros((1, 1, 3), dtype=np.uint8)
        source[0, 0] = (200, 30, 30)
        mask = np.array([[128]], dtype=np.uint8)
        coverage = 128 / 255
        expected = np.round(coverage * source[0, 0].astype(np.float64) + (1 - coverage) * GREEN)
        output = composite(source, mask)
        self.assertTrue(np.array_equal(output[0, 0], expected.astype(np.uint8)))


class SceneTests(unittest.TestCase):
    def test_frames_cover_the_hard_cases(self) -> None:
        for index in (0, 45, 89):
            frame = render_frame(index)
            mask = frame["mask"]
            self.assertTrue(set(np.unique(mask)).issubset({0, 255}))
            self.assertTrue(np.array_equal(mask == 255, frame["color_id"] > 0))
            self.assertEqual(int(np.sum(frame["line_width"] == 1)), 220)
            self.assertEqual(int(np.sum(frame["line_width"] == 2)), 440)
            self.assertEqual(int(np.sum(frame["line_width"] == 4)), 880)
            self.assertEqual(int(np.sum((frame["line_center"] == 255) & (frame["line_width"] == 1))), 220)
            self.assertEqual(int(np.sum((frame["line_center"] == 255) & (frame["line_width"] == 2))), 440)
            self.assertEqual(int(np.sum((frame["line_center"] == 255) & (frame["line_width"] == 4))), 440)
            self.assertGreater(int(np.sum(frame["text"] == 255)), 0)
            ax, ay = anchor(index)
            corner = frame["source"][ay + WHITE["y0"], ax + WHITE["x0"]]
            self.assertTrue(np.array_equal(corner, np.array(WHITE["rgb"], dtype=np.uint8)))
            center = frame["source"][ay + SKIN["cy"], ax + SKIN["cx"]]
            self.assertTrue(np.array_equal(center, np.array(SKIN["rgb"], dtype=np.uint8)))
            pure = (
                (frame["source"][..., 0] == 0)
                & (frame["source"][..., 1] == 255)
                & (frame["source"][..., 2] == 0)
            )
            self.assertFalse(np.any(pure))
            boxes = crop_boxes(index)
            self.assertEqual(set(boxes), {"line1px", "circle", "near_green"})
            filled = filled_shape(mask, frame["line_width"], frame["text"])
            d_in = distance_transform_edt(mask == 255)
            d_out = distance_transform_edt(mask == 0)
            for cid, name in COLOR_NAMES.items():
                sel = filled & (frame["color_id"] == cid)
                self.assertGreater(int(sel.sum()), 0, name)
                for band in (1, 2, 3, 4, 6, 8):
                    self.assertGreater(int(np.sum(sel & in_band(d_in, band))), 0, f"{name} d_in {band}")
            for band in (1, 2, 3, 4):
                self.assertGreater(int(np.sum((mask == 0) & in_band(d_out, band))), 0)
            for spec in LINES:
                self.assertGreater(int(np.sum(frame["line_width"] == spec["width"])), 0)

    def test_feather_keeps_the_interior_and_composites_exactly(self) -> None:
        frame = render_frame(0)
        feather = feather_mask(frame["mask"])
        d_in = distance_transform_edt(frame["mask"] == 255)
        d_out = distance_transform_edt(frame["mask"] == 0)
        self.assertTrue(np.all(feather[d_in >= 8] == 255))
        self.assertTrue(np.all(feather[d_out >= 8] == 0))
        self.assertGreater(int(np.sum((feather > 0) & (feather < 255))), 0)
        hard_out = composite(frame["source"], frame["mask"])
        feather_out = composite(frame["source"], feather)
        self.assertEqual(equality_counts(frame["source"], frame["mask"], hard_out), (0, 0))
        self.assertEqual(equality_counts(frame["source"], feather, feather_out), (0, 0))

    def test_png_roundtrip_keeps_equality(self) -> None:
        frame = render_frame(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_png(root / "source.png", frame["source"])
            save_png(root / "mask.png", frame["mask"])
            source = load_png(root / "source.png")
            mask = load_png(root / "mask.png")
            output = composite(source, mask)
            save_png(root / "out.png", output)
            self.assertEqual(equality_counts(source, mask, load_png(root / "out.png")), (0, 0))


class BlurTests(unittest.TestCase):
    def test_kernel_sums_to_one_and_a_step_blurs(self) -> None:
        kernel = gaussian_kernel(1.5)
        self.assertAlmostEqual(float(kernel.sum()), 1.0, places=12)
        image = np.zeros((32, 32), dtype=np.float64)
        image[:, :16] = 1.0
        blurred = gaussian_blur(image, 1.5)
        self.assertAlmostEqual(float(blurred[16, 8]), 1.0, places=6)
        self.assertAlmostEqual(float(blurred[16, 24]), 0.0, places=6)
        self.assertGreater(float(blurred[16, 15]), 0.2)
        self.assertLess(float(blurred[16, 15]), 0.95)


class EncodeCommandTests(unittest.TestCase):
    def test_commands_state_the_color_handling(self) -> None:
        for variant in VARIANTS:
            command = encode_command("frames/%05d.png", f"{variant['id']}.mp4", variant, "stamp")
            video_filter = command[command.index("-vf") + 1]
            self.assertEqual(
                video_filter,
                f"scale=out_color_matrix=bt709:out_range={variant['range']},format={variant['pix_fmt']}",
            )
            self.assertEqual(command[command.index("-colorspace") + 1], "bt709")
            self.assertEqual(command[command.index("-color_primaries") + 1], "bt709")
            self.assertEqual(command[command.index("-color_trc") + 1], "bt709")
            self.assertEqual(command[command.index("-color_range") + 1], variant["range"])
            self.assertIn("libx264", command)
            self.assertIn("-an", command)
            self.assertIn("30000/1001", command)
            self.assertIn("medium", command)
            if variant["id"] == "V3":
                self.assertIn("aq-mode=0:deblock=-2,-2", command)
            if variant["id"] == "V4":
                self.assertIn("high444", command)
            decode = decode_command("clip.mp4", "out/%05d.png", variant["range"])
            self.assertEqual(
                decode[decode.index("-vf") + 1],
                f"scale=in_color_matrix=bt709:in_range={variant['range']},format=rgb24",
            )

    def test_smoke_encode_roundtrip(self) -> None:
        smoke()


class RecommendationTests(unittest.TestCase):
    def test_recommendation_is_labeled_and_picks_the_lower_bleed(self) -> None:
        def fake(p95: float) -> dict:
            rim = {
                band: {color: {"p95": p95, "mean": 0.0} for color in ("white", "red", "near_green")}
                for band in ("1", "2")
            }
            return {"rim": rim, "interior": {"psnr": 40.0}, "background": {"mean": 1.0}}

        measurements = {variant["id"]: fake(5.0) for variant in VARIANTS}
        measurements["V2"] = fake(1.0)
        self.assertEqual(choose_variant(measurements), "V2")
        text = recommend(measurements)
        self.assertIn("INFERENCE", text)
        self.assertIn("UNCONFIRMED", text)
        self.assertIn("V2", text)


class BoundaryTests(unittest.TestCase):
    def test_no_network_imports(self) -> None:
        banned = ("urllib", "requests", "http.client", "httpx", "socket")
        for path in ROOT.glob("*.py"):
            if path.name == "test_sp3a.py":
                continue
            text = path.read_text(encoding="utf-8")
            for word in banned:
                self.assertNotIn(word, text, f"{path.name} mentions {word}")

    def test_text_constant_is_the_label(self) -> None:
        self.assertEqual(TEXT["text"], "SP3a")


if __name__ == "__main__":
    unittest.main()
