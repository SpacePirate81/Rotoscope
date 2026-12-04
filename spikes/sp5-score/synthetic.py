"""S5-SYN geometry. Truth comes from the pixels that are drawn.

Track A moves left to right behind one 260 px bar, then back, so it is fully
hidden twice. Track B drifts in the lower right and never meets the bar.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from frame_metrics import disk_dilate

WIDTH = 1280
HEIGHT = 720
N_FRAMES = 240
FPS = 30
BAR_X0 = 480
BAR_X1 = 740  # exclusive; width 260
BAR_COLOR = (72, 54, 36)
A_W = 160
A_H = 200
A_TOP = 160
A_RADIUS = 24
B_W = 150
B_H = 120
B_X0 = 1000
B_Y0 = 500
SEED = 1204


def classify(visible_fraction: float) -> str:
    if visible_fraction <= 0.0:
        return "hidden"
    if visible_fraction >= 0.95:
        return "visible"
    return "partial"


def _rounded(height: int, width: int, radius: int) -> np.ndarray:
    yy, xx = np.ogrid[:height, :width]
    inner_x0 = radius
    inner_x1 = width - radius
    inner_y0 = radius
    inner_y1 = height - radius
    dx = np.maximum(np.maximum(inner_x0 - xx, 0), xx - (inner_x1 - 1))
    dy = np.maximum(np.maximum(inner_y0 - yy, 0), yy - (inner_y1 - 1))
    return (dx * dx + dy * dy) <= radius * radius


def _sprite_a() -> tuple[np.ndarray, np.ndarray]:
    mask = _rounded(A_H, A_W, A_RADIUS)
    yy, xx = np.ogrid[:A_H, :A_W]
    color = np.zeros((A_H, A_W, 3), dtype=np.uint8)
    checker = ((xx // 14 + yy // 14) & 1) == 0
    color[checker] = (235, 190, 30)
    color[~checker] = (25, 25, 28)
    color[:, A_W // 2 - 5 : A_W // 2 + 5] = (190, 30, 40)
    color[A_H // 2 - 6 : A_H // 2 + 6, 18:42] = (250, 250, 250)
    return mask, color


def _sprite_b() -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.ogrid[:B_H, :B_W]
    cy = (B_H - 1) / 2.0
    cx = (B_W - 1) / 2.0
    mask = ((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2 <= 1.0
    color = np.zeros((B_H, B_W, 3), dtype=np.uint8)
    stripes = ((xx + yy) // 9) & 1 == 0
    color[stripes] = (30, 90, 190)
    color[~stripes] = (230, 235, 240)
    color[B_H // 2 - 5 : B_H // 2 + 5, :] = (20, 140, 80)
    return mask, color


SPRITE_A_MASK, SPRITE_A_COLOR = _sprite_a()
SPRITE_B_MASK, SPRITE_B_COLOR = _sprite_b()


def track_a_left() -> list[int]:
    """Horizontal left edge of track A for each frame. Two full hides: 20 then 8."""
    core: list[int] = []
    core += list(range(40, 321, 40))
    core += [340, 380, 420, 460]
    core += list(range(480, 576, 5))
    core += [590, 630, 670, 710, 720]
    core += [760, 820, 880, 940, 1000]
    core += [1000] * 24
    core += [960, 900, 840, 780]
    core += [700, 650, 620, 600]
    core += [575, 562, 549, 536, 523, 510, 497, 484]
    core += [460, 420, 380, 340]
    core += [300, 240, 180, 120, 80, 40]
    if len(core) > N_FRAMES:
        raise RuntimeError(f"track A path is {len(core)} frames, which is past {N_FRAMES}")
    gap = N_FRAMES - len(core)
    pre = gap // 2
    post = gap - pre
    return [40] * pre + core + [40] * post


def track_b_origin(frame: int) -> tuple[int, int]:
    x = int(round(B_X0 + frame * 0.35))
    y = int(round(B_Y0 + 6.0 * math.sin(frame * 2.0 * math.pi / N_FRAMES)))
    return x, y


def _paste_coverage(sprite: np.ndarray, left: int, top: int) -> tuple[int, int]:
    """Return (object pixels, object pixels covered by the bar)."""
    if left < 0 or top < 0 or left + sprite.shape[1] > WIDTH or top + sprite.shape[0] > HEIGHT:
        raise RuntimeError(f"sprite at {(left, top)} leaves the {WIDTH}x{HEIGHT} frame")
    cols = np.arange(sprite.shape[1]) + left
    covered_cols = (cols >= BAR_X0) & (cols < BAR_X1)
    object_px = int(np.count_nonzero(sprite))
    covered = int(np.count_nonzero(sprite[:, covered_cols]))
    return object_px, covered


def frame_truth(frame: int, left_a: int | None = None) -> dict:
    if left_a is None:
        left_a = track_a_left()[frame]
    a_px, a_cov = _paste_coverage(SPRITE_A_MASK, left_a, A_TOP)
    bx, by = track_b_origin(frame)
    b_px, b_cov = _paste_coverage(SPRITE_B_MASK, bx, by)
    a_frac = 1.0 - (a_cov / a_px)
    b_frac = 1.0 - (b_cov / b_px)
    return {
        "frame": frame,
        "1": {"visible_fraction": a_frac, "label": classify(a_frac), "left": left_a, "top": A_TOP},
        "2": {"visible_fraction": b_frac, "label": classify(b_frac), "left": bx, "top": by},
    }


def all_truth() -> list[dict]:
    lefts = track_a_left()
    return [frame_truth(i, lefts[i]) for i in range(N_FRAMES)]


def hidden_intervals(labels: list[str]) -> list[list[int]]:
    intervals = []
    start = None
    for index, label in enumerate(labels):
        if label == "hidden" and start is None:
            start = index
        elif label != "hidden" and start is not None:
            intervals.append([start, index - 1])
            start = None
    if start is not None:
        intervals.append([start, len(labels) - 1])
    return intervals


def _background() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    small = rng.integers(80, 170, size=(HEIGHT // 8, WIDTH // 8), dtype=np.int16)
    block = np.repeat(np.repeat(small, 8, axis=0), 8, axis=1)
    acc = block.astype(np.float32)
    for shift in (1, 2, 4, 8):
        acc += np.roll(block, shift, axis=0)
        acc += np.roll(block, -shift, axis=1)
    acc /= 9.0
    image = np.stack(
        [
            np.clip(acc + 8, 0, 255),
            np.clip(acc, 0, 255),
            np.clip(acc - 6, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    return image


BACKGROUND = _background()


def _paint(image: np.ndarray, sprite_mask: np.ndarray, sprite_color: np.ndarray, left: int, top: int) -> None:
    view = image[top : top + sprite_mask.shape[0], left : left + sprite_mask.shape[1]]
    view[sprite_mask] = sprite_color[sprite_mask]


def render_frame(frame: int, truth: dict | None = None) -> np.ndarray:
    if truth is None:
        truth = frame_truth(frame)
    image = BACKGROUND.copy()
    _paint(image, SPRITE_A_MASK, SPRITE_A_COLOR, truth["1"]["left"], truth["1"]["top"])
    _paint(image, SPRITE_B_MASK, SPRITE_B_COLOR, truth["2"]["left"], truth["2"]["top"])
    image[:, BAR_X0:BAR_X1] = BAR_COLOR
    return image


def object_mask(track: str, truth: dict) -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    if track == "1":
        sprite = SPRITE_A_MASK
    elif track == "2":
        sprite = SPRITE_B_MASK
    else:
        raise KeyError(track)
    info = truth[track]
    top = info["top"]
    left = info["left"]
    mask[top : top + sprite.shape[0], left : left + sprite.shape[1]] = sprite
    # The bar is opaque and drawn on top, so covered object pixels are not visible.
    mask[:, BAR_X0:BAR_X1] = False
    return mask


def interior_points(mask: np.ndarray, count: int = 3) -> list[list[int]]:
    """Pixel-center points inside the mask, inset from the edge."""
    inset = disk_dilate(~mask, 12)
    interior = mask & ~inset
    if int(np.count_nonzero(interior)) < count:
        interior = mask
    ys, xs = np.nonzero(interior)
    if xs.size < count:
        raise RuntimeError("the object does not contain enough pixels for the points")
    cx = float(xs.mean())
    cy = float(ys.mean())
    targets = [(cx, cy), (cx - 28.0, cy + 12.0), (cx + 22.0, cy - 16.0)]
    chosen: list[list[int]] = []
    for tx, ty in targets:
        dist = (xs - tx) ** 2 + (ys - ty) ** 2
        order = np.argsort(dist)
        for key in order:
            point = [int(xs[key]), int(ys[key])]
            if point not in chosen and mask[point[1], point[0]]:
                chosen.append(point)
                break
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise RuntimeError(f"could only place {len(chosen)} points")
    return chosen


def draw_points_preview(image: np.ndarray, points: list[list[int]]) -> np.ndarray:
    """A debug picture. Not a SAM input."""
    canvas = Image.fromarray(image, mode="RGB")
    pen = ImageDraw.Draw(canvas)
    for x, y in points:
        pen.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(0, 0, 0), width=2)
    return np.asarray(canvas)
