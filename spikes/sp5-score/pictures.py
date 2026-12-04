"""PNG pictures for S5-SYN. Words carry the meaning, not shade alone."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FONT_BOLD = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold and FONT_BOLD.is_file() else FONT_PATH
    if not path.is_file():
        raise FileNotFoundError(path)
    return ImageFont.truetype(str(path), size=size)


def _polyline(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], fill, width: int, dash: int = 0) -> None:
    if len(points) < 2:
        return
    if dash <= 0:
        draw.line(points, fill=fill, width=width)
        return
    for start, end in zip(points, points[1:]):
        length = max(abs(end[0] - start[0]), abs(end[1] - start[1]), 1.0)
        steps = int(length)
        for step in range(steps):
            if (step // dash) % 2 == 1:
                continue
            t0 = step / steps
            t1 = min((step + 1) / steps, 1.0)
            x0 = start[0] + (end[0] - start[0]) * t0
            y0 = start[1] + (end[1] - start[1]) * t0
            x1 = start[0] + (end[0] - start[0]) * t1
            y1 = start[1] + (end[1] - start[1]) * t1
            draw.line([(x0, y0), (x1, y1)], fill=fill, width=width)


def plot_scores(
    path: Path,
    scores_a: list[float | None],
    scores_b: list[float | None],
    area_share: list[float | None],
    iou_prev: list[float | None],
    hidden: list[bool],
) -> None:
    width, height = 1920, 1080
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    title = _font(36, bold=True)
    label = _font(28, bold=True)
    small = _font(22)
    draw.text((48, 24), "S5-SYN object score", font=title, fill=(0, 0, 0))
    draw.text((720, 28), "track A occluded, solid", font=label, fill=(0, 0, 0))
    draw.text((1180, 28), "track B control, dashed", font=label, fill=(0, 0, 0))

    x0, x1 = 110, 1860
    n = len(scores_a)
    score_top, score_bottom = 120, 640
    finite = [value for value in scores_a + scores_b if value is not None]
    if not finite:
        raise RuntimeError("there are no scores to plot")
    vmax = max(max(finite), 1.0)
    vmin = min(min(finite), -1.0)
    pad = 0.08 * (vmax - vmin)
    vmax += pad
    vmin -= pad

    def x_of(frame: int) -> float:
        if n == 1:
            return (x0 + x1) / 2
        return x0 + frame / (n - 1) * (x1 - x0)

    def y_of(value: float, top: int, bottom: int, lo: float, hi: float) -> float:
        return bottom - (value - lo) / (hi - lo) * (bottom - top)

    # Hidden spans are hatched and named. The word is the label.
    in_span = False
    span_start = 0
    spans = []
    for frame, flag in enumerate(list(hidden) + [False]):
        if flag and not in_span:
            in_span = True
            span_start = frame
        elif in_span and not flag:
            spans.append((span_start, frame - 1))
            in_span = False
    for start, end in spans:
        left = x_of(start)
        right = x_of(end)
        draw.rectangle([left, score_top, right, score_bottom], fill=(226, 226, 226))
        for y in range(score_top, score_bottom, 8):
            draw.line([(left, y), (min(right, left + 14), y + 6)], fill=(80, 80, 80), width=1)
        draw.text(((left + right) / 2 - 52, score_top + 8), "hidden", font=label, fill=(0, 0, 0))

    zero_y = y_of(0.0, score_top, score_bottom, vmin, vmax)
    draw.line([(x0, zero_y), (x1, zero_y)], fill=(0, 0, 0), width=3)
    draw.text((x1 - 110, zero_y - 36), "0 line", font=label, fill=(0, 0, 0))
    draw.rectangle([x0, score_top, x1, score_bottom], outline=(0, 0, 0), width=2)

    def series(values, top, bottom, lo, hi, dash):
        points = []
        for frame, value in enumerate(values):
            if value is None:
                if len(points) >= 2:
                    _polyline(draw, points, (0, 0, 0), 3, dash)
                points = []
                continue
            points.append((x_of(frame), y_of(value, top, bottom, lo, hi)))
        if len(points) >= 2:
            _polyline(draw, points, (0, 0, 0), 3, dash)

    series(scores_a, score_top, score_bottom, vmin, vmax, 0)
    series(scores_b, score_top, score_bottom, vmin, vmax, 6)

    for tick in range(0, n, 30):
        x = x_of(tick)
        draw.line([(x, score_bottom), (x, score_bottom + 8)], fill=(0, 0, 0), width=2)
        draw.text((x - 16, score_bottom + 12), str(tick), font=small, fill=(0, 0, 0))
    draw.text((x0, score_bottom + 48), "frame number", font=small, fill=(0, 0, 0))
    draw.text((24, (score_top + score_bottom) / 2), "score", font=small, fill=(0, 0, 0))

    low_top, low_bottom = 760, 1000
    draw.text((x0, 700), "track A area share, solid", font=label, fill=(0, 0, 0))
    draw.text((760, 700), "track A IoU with previous frame, dashed", font=label, fill=(0, 0, 0))
    draw.rectangle([x0, low_top, x1, low_bottom], outline=(0, 0, 0), width=2)
    series(area_share, low_top, low_bottom, 0.0, 1.0, 0)
    series(iou_prev, low_top, low_bottom, 0.0, 1.0, 6)
    draw.text((24, (low_top + low_bottom) / 2), "0 to 1", font=small, fill=(0, 0, 0))
    image.save(path)
