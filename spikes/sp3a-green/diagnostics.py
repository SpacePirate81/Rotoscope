"""16:9 diagnostic PNGs for frame 45. Numbers are drawn, not color alone."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import DIAG_FRAME, DIAGNOSTICS, FONT_PATH, RESULTS, WORK, die, frame_name, g_excess, load_png

CROP_LABELS = (
    ("line1px", "1 px line"),
    ("circle", "circle edge"),
    ("near_green", "near-green edge"),
)
MONO_PATH = FONT_PATH.with_name("DejaVuSansMono.ttf")


def _zoom(image: np.ndarray, factor: int = 4) -> np.ndarray:
    return np.repeat(np.repeat(image, factor, axis=0), factor, axis=1)


def _heat(delta: np.ndarray) -> np.ndarray:
    clipped = np.clip(delta, -20.0, 40.0)
    gray = np.round((clipped + 20.0) / 60.0 * 255.0).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _font(size: int, mono: bool = False) -> ImageFont.ImageFont:
    path = MONO_PATH if mono else FONT_PATH
    if not path.is_file():
        die("A font for the diagnostic captions is missing.", str(path))
    return ImageFont.truetype(str(path), size=size)


def render_diagnostic(variant_id: str, crop_key: str, crop_label: str, box, stamp: str) -> Path:
    x, y, w, h = box
    name = frame_name(DIAG_FRAME)
    source = load_png(WORK / "source" / name)
    composite_dir = "composite_feather" if variant_id == "V1F" else "composite_hard"
    lossless = load_png(WORK / composite_dir / name)
    decoded = load_png(WORK / "decoded" / variant_id / name)
    delta = g_excess(decoded) - g_excess(source)
    crop_delta = delta[y:y + h, x:x + w]
    panels = (
        ("source", _zoom(source[y:y + h, x:x + w])),
        ("lossless composite", _zoom(lossless[y:y + h, x:x + w])),
        ("decoded MP4", _zoom(decoded[y:y + h, x:x + w])),
    )
    heat = _zoom(_heat(crop_delta))
    canvas = np.full((1080, 1920, 3), 255, dtype=np.uint8)
    panel_y = 150
    panel_x = [40, 460, 880]
    for (label, panel), origin in zip(panels, panel_x):
        ph, pw = panel.shape[:2]
        canvas[panel_y:panel_y + ph, origin:origin + pw] = panel
    heat_y = 430
    hh, hw = heat.shape[:2]
    canvas[heat_y:heat_y + hh, 40:40 + hw] = heat
    bar_w = 720
    bar = np.zeros((36, bar_w), dtype=np.uint8)
    for column in range(bar_w):
        value = -20.0 + 60.0 * (column / (bar_w - 1))
        bar[:, column] = int(round((value + 20.0) / 60.0 * 255.0))
    bar_rgb = np.stack([bar, bar, bar], axis=-1)
    canvas[700:736, 40:40 + bar_w] = bar_rgb

    image = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(image)
    title_font = _font(32)
    label_font = _font(24)
    small_font = _font(22)
    mono = _font(22, mono=True)
    draw.text(
        (40, 24),
        f"SP3a {variant_id} | crop {crop_label} | frame {DIAG_FRAME} | {stamp}",
        font=title_font,
        fill=(0, 0, 0),
    )
    draw.text(
        (40, 70),
        f"crop origin x={x} y={y} w={w} h={h}. 4x nearest-neighbor zoom. Black text on white.",
        font=small_font,
        fill=(0, 0, 0),
    )
    for (label, panel), origin in zip(panels, panel_x):
        ph, pw = panel.shape[:2]
        draw.rectangle([origin - 2, panel_y - 2, origin + pw + 1, panel_y + ph + 1], outline=(0, 0, 0), width=2)
        draw.text((origin, 112), label, font=label_font, fill=(0, 0, 0))
    draw.rectangle([38, heat_y - 2, 40 + hw + 1, heat_y + hh + 1], outline=(0, 0, 0), width=2)
    draw.text(
        (40, 390),
        "delta G_excess heatmap, scale -20 to +40. Gray shows the value. The numbers are the scale.",
        font=small_font,
        fill=(0, 0, 0),
    )
    for value in (-20, -10, 0, 10, 20, 30, 40):
        column = int(round((value + 20) / 60.0 * (bar_w - 1)))
        draw.line([(40 + column, 736), (40 + column, 748)], fill=(0, 0, 0), width=2)
        draw.text((40 + column - 16, 752), str(value), font=small_font, fill=(0, 0, 0))
    outside = int(np.sum((crop_delta < -20.0) | (crop_delta > 40.0)))
    summary = (
        f"crop delta G_excess mean {float(crop_delta.mean()):.2f}  "
        f"p95 {float(np.percentile(crop_delta, 95, method='linear')):.2f}  "
        f"min {float(crop_delta.min()):.2f}  max {float(crop_delta.max()):.2f}  "
        f"pixels outside -20 to +40: {outside}"
    )
    draw.text((40, 800), summary, font=small_font, fill=(0, 0, 0))
    cy, cx = h // 2, w // 2
    grid = crop_delta[cy - 3:cy + 4, cx - 3:cx + 4]
    draw.text((40, 850), "center 7 by 7 of delta G_excess, integers, feature near the middle", font=small_font, fill=(0, 0, 0))
    for row in range(grid.shape[0]):
        text = " ".join(f"{int(round(float(value))):+4d}" for value in grid[row])
        draw.text((40, 890 + row * 26), text, font=mono, fill=(0, 0, 0))

    DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
    path = DIAGNOSTICS / f"diag_{variant_id}_{crop_key}.png"
    image.save(path)
    return path


def main() -> None:
    from scene import crop_boxes

    stamp_path = RESULTS / "stamp.json"
    if not stamp_path.is_file():
        die("The version stamp file is missing, so diagnostics did not start.", str(stamp_path))
    stamp_payload = json.loads(stamp_path.read_text(encoding="utf-8"))
    stamp = f"{stamp_payload['git']}_{stamp_payload['time']}"
    commands_path = RESULTS / "commands.json"
    if not commands_path.is_file():
        die("commands.json is missing, so diagnostics have no variants.", str(commands_path))
    variant_ids = list(json.loads(commands_path.read_text(encoding="utf-8")).keys())
    boxes = crop_boxes(DIAG_FRAME)
    written = []
    for variant_id in variant_ids:
        for crop_key, crop_label in CROP_LABELS:
            path = render_diagnostic(variant_id, crop_key, crop_label, boxes[crop_key], stamp)
            written.append(str(path.name))
            print(f"diagnostic {path.name}")
    (RESULTS / "diagnostics.json").write_text(json.dumps({"frame": DIAG_FRAME, "files": written}, indent=2) + "\n", encoding="utf-8")
    print(f"diagnostics: {len(written)} images")


if __name__ == "__main__":
    main()
