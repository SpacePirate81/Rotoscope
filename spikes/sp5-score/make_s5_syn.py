"""Write the S5-SYN JPEG folder, the truth file, and the frame-0 points."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from synthetic import (
    FPS,
    HEIGHT,
    N_FRAMES,
    WIDTH,
    all_truth,
    hidden_intervals,
    interior_points,
    object_mask,
    render_frame,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out" / "S5-SYN"
FRAMES = OUT / "frames"


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    rows = all_truth()
    labels = {
        "1": [row["1"]["label"] for row in rows],
        "2": [row["2"]["label"] for row in rows],
    }
    intervals = {track: hidden_intervals(labels[track]) for track in ("1", "2")}
    if [end - start + 1 for start, end in intervals["1"]] != [20, 8]:
        raise RuntimeError(f"track A hidden intervals are {intervals['1']}, not 20 and 8 frames")
    if intervals["2"]:
        raise RuntimeError("track B is hidden on at least one frame")

    frame0 = rows[0]
    points = {}
    for track in ("1", "2"):
        mask = object_mask(track, frame0)
        chosen = interior_points(mask, 3)
        for x, y in chosen:
            if not mask[y, x]:
                raise RuntimeError(f"point {(x, y)} is not on track {track}")
        points[track] = {"points": chosen, "labels": [1, 1, 1]}

    for frame, row in enumerate(rows):
        image = render_frame(frame, row)
        # 4:4:4 JPEG so the printed pattern is not softened before SAM sees it.
        Image.fromarray(image, mode="RGB").save(
            FRAMES / f"{frame:05d}.jpg",
            quality=95,
            subsampling=0,
        )

    truth = {
        "clip": "S5-SYN",
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "frame_count": N_FRAMES,
        "upright": True,
        "definition": "hidden means none of the object pixels are visible, visible means 95 percent or more, partial is anything between",
        "bar_x0_inclusive": 480,
        "bar_x1_exclusive": 740,
        "jpeg_subsampling": "4:4:4",
        "jpeg_quality": 95,
        "tracks": {
            "1": {
                "role": "occluded",
                "labels": labels["1"],
                "visible_fraction": [row["1"]["visible_fraction"] for row in rows],
            },
            "2": {
                "role": "control",
                "labels": labels["2"],
                "visible_fraction": [row["2"]["visible_fraction"] for row in rows],
            },
        },
        "hidden_intervals": {track: intervals[track] for track in ("1", "2")},
    }
    point_file = {
        "clip": "S5-SYN",
        "frame": 0,
        "convention": "pixel-center. An integer is the center of that source pixel, which is the convention the SP5 packet attributes to SP6. SP6 was not run.",
        "tracks": points,
    }
    (OUT / "truth_S5-SYN.json").write_text(json.dumps(truth, indent=2) + "\n")
    (OUT / "points_S5-SYN.json").write_text(json.dumps(point_file, indent=2) + "\n")
    print(
        f"S5-SYN wrote {N_FRAMES} frames. Track A hidden intervals {intervals['1']}.",
        flush=True,
    )
    return {"frames": N_FRAMES, "intervals": intervals["1"], "points": points}


if __name__ == "__main__":
    try:
        build()
    except Exception as exc:
        from errors import die

        die("S5-SYN could not be written.", exc)
