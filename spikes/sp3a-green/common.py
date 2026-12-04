"""Shared paths, failure handling, and small image math for SP3a."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
RESULTS = ROOT / "results"
HANDOFF = ROOT / "handoff"
DIAGNOSTICS = RESULTS / "diagnostics"

N_FRAMES = 90
WIDTH = 1920
HEIGHT = 1080
FPS_NUM = 30000
FPS_DEN = 1001
DIAG_FRAME = 45
GREEN = np.array([0, 255, 0], dtype=np.float64)
NAVY = (0, 0, 128)
FONT_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")

RIM_BANDS = (1, 2, 3, 4, 6, 8)
FRINGE_BANDS = (1, 2, 3, 4)
LINE_WIDTHS = (1, 2, 4)


def die(sentence: str, err: BaseException | str | None = None) -> None:
    """Print a plain sentence plus the raw error, then exit non-zero."""
    lines = [sentence]
    if err is not None and str(err) != "":
        lines.append(str(err))
    text = "\n".join(lines)
    print(text)
    print(text, file=sys.stderr)
    raise SystemExit(1)


def frame_name(index: int) -> str:
    return f"{index:05d}.png"


def g_excess(image: np.ndarray) -> np.ndarray:
    """G - (R + B) / 2."""
    values = image.astype(np.float64)
    return values[..., 1] - (values[..., 0] + values[..., 2]) / 2.0


def euclidean_to_green(pixels: np.ndarray) -> np.ndarray:
    """Euclidean RGB distance from (0, 255, 0). pixels is N×3."""
    if pixels.size == 0:
        return np.zeros(0, dtype=np.float64)
    diff = pixels.astype(np.float64) - GREEN
    return np.sqrt(np.sum(diff * diff, axis=-1))


def in_band(distance: np.ndarray, band: int) -> np.ndarray:
    """Band k is k-0.5 <= distance < k+0.5."""
    return (distance >= (band - 0.5)) & (distance < (band + 0.5))


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "inf"
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def save_png(path: Path, array: np.ndarray, compress_level: int = 1) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    if array.ndim == 2:
        image = Image.fromarray(array, mode="L")
    elif array.ndim == 3 and array.shape[2] == 3:
        image = Image.fromarray(array, mode="RGB")
    else:
        die(f"Could not write {path.name} because the array is not grayscale or RGB.", f"shape={array.shape}")
    image.save(path, compress_level=compress_level)


def load_png(path: Path) -> np.ndarray:
    from PIL import Image

    if not path.is_file():
        die(f"A frame file is missing: {path.name}.", str(path))
    with Image.open(path) as image:
        array = np.array(image)
    return array


def duration_seconds(frame_count: int = N_FRAMES) -> float:
    return frame_count * FPS_DEN / FPS_NUM
