"""Per-frame mask metrics from roadmap section 7.2.

Proposal: keep for Phase 2, pending Wil's OK. Masks are binarized at logit > 0.
"""

from __future__ import annotations

import math

import numpy as np

EDGE_RADIUS = 3


def disk_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """True where a True pixel lies within `radius` px (Euclidean)."""
    src = np.asarray(mask, dtype=bool)
    if radius <= 0:
        return src.copy()
    padded = np.pad(src, radius, mode="constant", constant_values=False)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (radius * 2 + 1, radius * 2 + 1)
    )
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    kernel = (yy * yy + xx * xx) <= radius * radius
    return np.any(windows & kernel, axis=(-1, -2))


def _boundary(mask: np.ndarray) -> np.ndarray:
    """Pixels on either side of a 4-connected mask edge."""
    up = np.zeros_like(mask)
    up[1:] = mask[:-1]
    down = np.zeros_like(mask)
    down[:-1] = mask[1:]
    left = np.zeros_like(mask)
    left[:, 1:] = mask[:, :-1]
    right = np.zeros_like(mask)
    right[:, :-1] = mask[:, 1:]
    neighbor_diff = (mask != up) | (mask != down) | (mask != left) | (mask != right)
    # A pixel with no neighbors (1x1) still counts, and image-border foreground counts.
    return neighbor_diff


def edge_band(mask: np.ndarray, radius: int = EDGE_RADIUS) -> np.ndarray:
    boundary = _boundary(mask)
    if not np.any(boundary):
        return boundary
    return disk_dilate(boundary, radius)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    out = np.empty(values.shape, dtype=np.float64)
    pos = values >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-values[pos]))
    exp_v = np.exp(values[~pos])
    out[~pos] = exp_v / (1.0 + exp_v)
    return out


def _centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _iou(current: np.ndarray, previous: np.ndarray) -> float:
    intersection = np.count_nonzero(current & previous)
    union = np.count_nonzero(current | previous)
    if union == 0:
        return 1.0
    return float(intersection) / float(union)


def frame_metrics(
    logits: np.ndarray,
    prev_mask: np.ndarray | None,
    object_score: float | None,
) -> dict:
    """Roadmap 7.2 fields for one track on one frame.

    area_change is (area_px - previous area_px) / previous area_px.
    It is null on the first frame and when the previous area is 0.
    iou_prev is 1 when both masks are empty. centroid_shift_px is null
    when either mask is empty. edge_certainty is null when the edge band is empty.
    """
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError(f"logits must be a 2-D array, got shape {scores.shape}")
    mask = scores > 0
    height, width = mask.shape
    area_px = int(np.count_nonzero(mask))
    area_share = float(area_px) / float(height * width)
    empty = area_px == 0
    centroid = _centroid(mask)

    area_change = None
    iou_prev = None
    centroid_shift_px = None
    if prev_mask is not None:
        previous = np.asarray(prev_mask, dtype=bool)
        if previous.shape != mask.shape:
            raise ValueError(
                f"previous mask shape {previous.shape} does not match {mask.shape}"
            )
        prev_area = int(np.count_nonzero(previous))
        if prev_area > 0:
            area_change = float(area_px - prev_area) / float(prev_area)
        iou_prev = _iou(mask, previous)
        prev_centroid = _centroid(previous)
        if centroid is not None and prev_centroid is not None:
            dx = centroid[0] - prev_centroid[0]
            dy = centroid[1] - prev_centroid[1]
            centroid_shift_px = float(math.hypot(dx, dy))

    band = edge_band(mask, EDGE_RADIUS)
    edge_certainty = None
    if np.any(band):
        certainty = np.abs(2.0 * _sigmoid(scores[band]) - 1.0)
        edge_certainty = float(np.mean(certainty))

    return {
        "area_px": area_px,
        "area_share": area_share,
        "area_change": area_change,
        "iou_prev": iou_prev,
        "centroid_x": None if centroid is None else centroid[0],
        "centroid_y": None if centroid is None else centroid[1],
        "centroid_shift_px": centroid_shift_px,
        "empty": empty,
        "object_score": None if object_score is None else float(object_score),
        "edge_certainty": edge_certainty,
    }
