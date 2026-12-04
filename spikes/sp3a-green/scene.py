"""Synthetic 1920×1080 scene for SP3a. No real footage."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import FONT_PATH, HEIGHT, N_FRAMES, WIDTH, die

# Local boxes. x1 and y1 are exclusive. The anchor moves the whole scene.
WHITE = dict(name="white", cid=1, x0=0, x1=240, y0=40, y1=200, rgb=(240, 240, 235))
RED = dict(name="red", cid=5, x0=0, x1=220, y0=230, y1=390, rgb=(200, 30, 30))
BLUE = dict(name="blue", cid=6, x0=260, x1=480, y0=230, y1=390, rgb=(30, 60, 200))
NEAR = dict(name="near_green", cid=7, x0=520, x1=760, y0=220, y1=400, rgb=(60, 160, 70))
DARK = dict(name="dark", cid=3, x0=760, x1=940, y0=40, y1=170, rgb=(35, 35, 40))
RECTS = (WHITE, RED, BLUE, NEAR, DARK)

GREY = dict(name="grey", cid=2, cx=400, cy=110, rad=80, rgb=(150, 152, 155))
SKIN = dict(name="skin", cid=4, cx=640, cy=100, rad=70, rgb=(205, 160, 130))

LINES = (
    dict(name="dark", cid=3, width=1, x=860, y0=230, y1=450, rgb=(35, 35, 40)),
    dict(name="red", cid=5, width=2, x=920, y0=230, y1=450, rgb=(200, 30, 30)),
    dict(name="blue", cid=6, width=4, x=990, y0=230, y1=450, rgb=(30, 60, 200)),
)

TEXT = dict(name="white", cid=1, xy=(1100, 48), text="SP3a", rgb=(240, 240, 235), size=32)

COLOR_NAMES = {
    1: "white",
    2: "grey",
    3: "dark",
    4: "skin",
    5: "red",
    6: "blue",
    7: "near_green",
}

CROP_W = 96
CROP_H = 54

_BACKGROUND: np.ndarray | None = None
_FONT: ImageFont.ImageFont | None = None


def anchor(frame: int) -> tuple[int, int]:
    """A few pixels of motion per frame. Frame 0 is the leftmost position."""
    ax = 160 + frame * 3
    ay = 200 + int(round(math.sin(frame * 2.0 * math.pi / N_FRAMES) * 6.0))
    return ax, ay


def background() -> np.ndarray:
    """Static textured plate: smooth gradients plus mild block noise. Seed 1204."""
    global _BACKGROUND
    if _BACKGROUND is not None:
        return _BACKGROUND
    rng = np.random.default_rng(1204)
    xs = np.linspace(0.0, 1.0, WIDTH, dtype=np.float64)[None, :]
    ys = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float64)[:, None]
    base = np.empty((HEIGHT, WIDTH, 3), dtype=np.float64)
    base[..., 0] = 30 + 70 * xs + 25 * ys
    base[..., 1] = 45 + 20 * xs + 40 * ys
    base[..., 2] = 80 + 50 * (1.0 - xs) + 15 * ys
    coarse = rng.integers(-8, 9, size=(HEIGHT // 8, WIDTH // 8, 3))
    texture = np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1)
    image = np.clip(np.round(base + texture), 0, 255).astype(np.uint8)
    pure_green = (image[..., 0] == 0) & (image[..., 1] == 255) & (image[..., 2] == 0)
    image[pure_green, 2] = 1
    _BACKGROUND = image
    return _BACKGROUND


def _font() -> ImageFont.ImageFont:
    global _FONT
    if _FONT is None:
        if not FONT_PATH.is_file():
            die("The DejaVu font for the synthetic text is missing.", str(FONT_PATH))
        _FONT = ImageFont.truetype(str(FONT_PATH), size=TEXT["size"])
    return _FONT


def _paint_rect(frame: int, mask, color_id, source, spec, ax: int, ay: int) -> None:
    y0, y1 = ay + spec["y0"], ay + spec["y1"]
    x0, x1 = ax + spec["x0"], ax + spec["x1"]
    if y0 < 0 or x0 < 0 or y1 > HEIGHT or x1 > WIDTH:
        die("A filled shape landed outside the frame.", f"frame {frame} {spec['name']} box {(x0, y0, x1, y1)}")
    view = mask[y0:y1, x0:x1]
    if np.any(view != 0):
        die("Subject shapes overlap.", f"frame {frame} {spec['name']}")
    view[:] = 255
    color_id[y0:y1, x0:x1] = spec["cid"]
    source[y0:y1, x0:x1] = np.array(spec["rgb"], dtype=np.uint8)


def _paint_mask(frame: int, mask, color_id, source, sel, rgb, cid: int, name: str) -> None:
    if not np.any(sel):
        die("A subject shape drew no pixels.", f"frame {frame} {name}")
    if np.any(mask[sel] != 0):
        die("Subject shapes overlap.", f"frame {frame} {name} pixels {int(np.sum(mask[sel] != 0))}")
    mask[sel] = 255
    color_id[sel] = cid
    source[sel] = np.array(rgb, dtype=np.uint8)


def render_frame(frame: int) -> dict[str, np.ndarray]:
    """Return source RGB, hard mask, color ids, line widths, line centers, and text mask.

    The circle is anti-aliased in the source. Its hard mask is the coverage >= 0.5
    region. Every other shape is a hard color. The mask itself is only 0 or 255.
    """
    if frame < 0 or frame >= N_FRAMES:
        die("Frame index is outside 0..89.", str(frame))
    ax, ay = anchor(frame)
    source = background().copy()
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    color_id = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    line_width = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    line_center = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    text_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

    for spec in RECTS:
        _paint_rect(frame, mask, color_id, source, spec, ax, ay)

    yy, xx = np.ogrid[0:HEIGHT, 0:WIDTH]
    diamond = np.abs(xx - (ax + GREY["cx"])) + np.abs(yy - (ay + GREY["cy"])) <= GREY["rad"]
    _paint_mask(frame, mask, color_id, source, diamond, GREY["rgb"], GREY["cid"], GREY["name"])

    radius = np.sqrt((xx - (ax + SKIN["cx"])) ** 2 + (yy - (ay + SKIN["cy"])) ** 2)
    coverage = np.clip(SKIN["rad"] + 0.5 - radius, 0.0, 1.0)
    circle = coverage >= 0.5
    if np.any(mask[circle] != 0):
        die("The circle overlaps another shape.", f"frame {frame}")
    mask[circle] = 255
    color_id[circle] = SKIN["cid"]
    background_pixels = source[circle].astype(np.float64)
    weight = coverage[circle][:, None]
    skin = np.array(SKIN["rgb"], dtype=np.float64)
    blended = weight * skin + (1.0 - weight) * background_pixels
    source[circle] = np.clip(np.round(blended), 0, 255).astype(np.uint8)

    for spec in LINES:
        y0, y1 = ay + spec["y0"], ay + spec["y1"]
        x0 = ax + spec["x"]
        x1 = x0 + spec["width"]
        if y0 < 0 or x0 < 0 or y1 > HEIGHT or x1 > WIDTH:
            die("A thin line landed outside the frame.", f"frame {frame} width {spec['width']}")
        view = mask[y0:y1, x0:x1]
        if np.any(view != 0):
            die("A thin line overlaps another shape.", f"frame {frame} width {spec['width']}")
        view[:] = 255
        color_id[y0:y1, x0:x1] = spec["cid"]
        source[y0:y1, x0:x1] = np.array(spec["rgb"], dtype=np.uint8)
        line_width[y0:y1, x0:x1] = spec["width"]
        if spec["width"] == 4:
            line_center[y0:y1, x0 + 1:x0 + 3] = 255
        else:
            line_center[y0:y1, x0:x1] = 255

    canvas = Image.new("L", (WIDTH, HEIGHT), 0)
    draw = ImageDraw.Draw(canvas)
    draw.text((ax + TEXT["xy"][0], ay + TEXT["xy"][1]), TEXT["text"], font=_font(), fill=255)
    alpha = np.asarray(canvas)
    text_sel = alpha >= 128
    if not np.any(text_sel):
        die("The synthetic text drew no pixels.", f"frame {frame}")
    if np.any(mask[text_sel] != 0):
        die("The synthetic text overlaps another shape.", f"frame {frame} pixels {int(np.sum(mask[text_sel] != 0))}")
    mask[text_sel] = 255
    color_id[text_sel] = TEXT["cid"]
    source[text_sel] = np.array(TEXT["rgb"], dtype=np.uint8)
    text_mask[text_sel] = 255

    return {
        "source": source,
        "mask": mask,
        "color_id": color_id,
        "line_width": line_width,
        "line_center": line_center,
        "text": text_mask,
    }


def crop_box_at(frame: int, local_x: int, local_y: int) -> tuple[int, int, int, int]:
    ax, ay = anchor(frame)
    x = ax + local_x - CROP_W // 2
    y = ay + local_y - CROP_H // 2
    if x < 0 or y < 0 or x + CROP_W > WIDTH or y + CROP_H > HEIGHT:
        die(
            "A diagnostic crop fell outside the frame.",
            f"frame {frame} origin {(x, y)} size {(CROP_W, CROP_H)}",
        )
    return (x, y, CROP_W, CROP_H)


def crop_boxes(frame: int) -> dict[str, tuple[int, int, int, int]]:
    line = LINES[0]
    return {
        "line1px": crop_box_at(frame, line["x"], (line["y0"] + line["y1"]) // 2),
        "circle": crop_box_at(frame, SKIN["cx"] + SKIN["rad"], SKIN["cy"]),
        "near_green": crop_box_at(frame, NEAR["x1"] - 1, (NEAR["y0"] + NEAR["y1"]) // 2),
    }
