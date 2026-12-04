"""Write the synthetic source, the hard mask, and the 1.5 px feathered mask."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from common import N_FRAMES, WORK, die, frame_name, save_png
from scene import render_frame

FEATHER_SIGMA = 1.5
FEATHER_SNAP = 6


def gaussian_kernel(sigma: float) -> np.ndarray:
    radius = int(math.ceil(sigma * 4.0))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    return kernel


def _convolve_axis(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    radius = len(kernel) // 2
    if axis == 1:
        padded = np.pad(image, ((0, 0), (radius, radius)), mode="constant")
        acc = np.zeros_like(image)
        width = image.shape[1]
        for index, weight in enumerate(kernel):
            acc += weight * padded[:, index:index + width]
        return acc
    if axis == 0:
        padded = np.pad(image, ((radius, radius), (0, 0)), mode="constant")
        acc = np.zeros_like(image)
        height = image.shape[0]
        for index, weight in enumerate(kernel):
            acc += weight * padded[index:index + height, :]
        return acc
    die("Gaussian blur was asked for an axis other than height or width.", str(axis))


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian. Edges outside the frame are treated as 0."""
    values = np.asarray(image, dtype=np.float64)
    kernel = gaussian_kernel(sigma)
    blurred = _convolve_axis(values, kernel, 1)
    return _convolve_axis(blurred, kernel, 0)


def feather_mask(hard: np.ndarray) -> np.ndarray:
    """1.5 px Gaussian feather of a binary mask.

    The kernel is truncated at 4 sigma. Pixels at least 6 px from the edge are
    snapped back to 0 or 255 so the float tail does not mark the interior as
    fractional. The edge band stays the Gaussian.
    """
    if hard.dtype != np.uint8 or hard.ndim != 2:
        die("The hard mask passed to the feather is not a grayscale uint8 image.", f"dtype={hard.dtype} ndim={hard.ndim}")
    hard01 = (hard == 255).astype(np.float64)
    blurred = np.clip(gaussian_blur(hard01, FEATHER_SIGMA), 0.0, 1.0)
    deep_in = distance_transform_edt(hard == 255) >= FEATHER_SNAP
    deep_out = distance_transform_edt(hard == 0) >= FEATHER_SNAP
    blurred[deep_in] = 1.0
    blurred[deep_out] = 0.0
    feather = np.clip(np.round(blurred * 255.0), 0, 255).astype(np.uint8)
    feather[deep_in] = 255
    feather[deep_out] = 0
    return feather


def main() -> None:
    folders = {
        "source": WORK / "source",
        "mask_hard": WORK / "mask_hard",
        "mask_feather": WORK / "mask_feather",
        "color_id": WORK / "color_id",
        "line_width": WORK / "line_width",
        "line_center": WORK / "line_center",
        "text": WORK / "text",
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    fractional_counts = []
    for index in range(N_FRAMES):
        frame = render_frame(index)
        hard = frame["mask"]
        if not np.isin(hard, (0, 255)).all():
            die(f"Hard mask frame {index} is not binary.", "values other than 0 and 255")
        feather = feather_mask(hard)
        fractional = int(np.sum((feather > 0) & (feather < 255)))
        if fractional == 0:
            die(
                f"Frame {index} feather mask has no fractional pixels.",
                "expected a 1.5 px Gaussian feather",
            )
        fractional_counts.append(fractional)
        name = frame_name(index)
        save_png(folders["source"] / name, frame["source"])
        save_png(folders["mask_hard"] / name, hard)
        save_png(folders["mask_feather"] / name, feather)
        save_png(folders["color_id"] / name, frame["color_id"])
        save_png(folders["line_width"] / name, frame["line_width"])
        save_png(folders["line_center"] / name, frame["line_center"])
        save_png(folders["text"] / name, frame["text"])
        if index % 10 == 0 or index == N_FRAMES - 1:
            print(f"source frame {index} written, feather fractional pixels {fractional}")

    print(
        f"source frames: {N_FRAMES}. "
        f"feather fractional pixels min {min(fractional_counts)} max {max(fractional_counts)}"
    )


if __name__ == "__main__":
    main()
