"""Composite source onto pure green and run the cut-only pixel-equality check."""

from __future__ import annotations

import json

import numpy as np
from scipy.ndimage import distance_transform_edt

from common import N_FRAMES, RESULTS, WORK, die, frame_name, jsonable, load_png, save_png

GREEN_U8 = np.array([0, 255, 0], dtype=np.uint8)


def composite(source: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """out = m * source + (1 - m) * (0, 255, 0), m = mask / 255, float64, round to uint8."""
    coverage = mask.astype(np.float64) / 255.0
    source_f = source.astype(np.float64)
    green = np.array([0.0, 255.0, 0.0])
    mixed = coverage[..., None] * source_f + (1.0 - coverage[..., None]) * green
    return np.clip(np.round(mixed), 0, 255).astype(np.uint8)


def equality_counts(source: np.ndarray, mask: np.ndarray, output: np.ndarray) -> tuple[int, int]:
    """Return (opaque pixels that differ, mask-0 pixels that are not pure green)."""
    opaque = mask == 255
    empty = mask == 0
    opaque_diff = 0
    green_diff = 0
    if np.any(opaque):
        opaque_diff = int(np.sum(np.any(output[opaque] != source[opaque], axis=-1)))
    if np.any(empty):
        green_diff = int(np.sum(np.any(output[empty] != GREEN_U8, axis=-1)))
    return opaque_diff, green_diff


def _load_pair(index: int, mask_folder: str) -> tuple[np.ndarray, np.ndarray]:
    name = frame_name(index)
    source = load_png(WORK / "source" / name)
    mask = load_png(WORK / mask_folder / name)
    if source.ndim != 3 or source.shape[2] != 3:
        die(f"Source frame {index} is not RGB.", f"shape={getattr(source, 'shape', None)}")
    if mask.ndim != 2:
        die(f"Mask frame {index} in {mask_folder} is not grayscale.", f"shape={mask.shape}")
    if source.shape[:2] != mask.shape:
        die(f"Source and mask frame {index} sizes differ.", f"source={source.shape} mask={mask.shape}")
    return source, mask


def main() -> None:
    hard_dir = WORK / "composite_hard"
    feather_dir = WORK / "composite_feather"
    hard_dir.mkdir(parents=True, exist_ok=True)
    feather_dir.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    failures = []
    records = []
    for index in range(N_FRAMES):
        hard_source, hard_mask = _load_pair(index, "mask_hard")
        feather_source, feather_mask = _load_pair(index, "mask_feather")
        if not np.array_equal(hard_source, feather_source):
            die(f"Frame {index} source read back differently for the two mask sets.", "arrays differ")

        hard_out = composite(hard_source, hard_mask)
        feather_out = composite(feather_source, feather_mask)
        save_png(hard_dir / frame_name(index), hard_out)
        save_png(feather_dir / frame_name(index), feather_out)

        # Check the files that later steps read, not only the arrays just written.
        hard_read = load_png(hard_dir / frame_name(index))
        feather_read = load_png(feather_dir / frame_name(index))
        hard_opaque, hard_green = equality_counts(hard_source, hard_mask, hard_read)
        feather_opaque, feather_green = equality_counts(feather_source, feather_mask, feather_read)

        deep = distance_transform_edt(hard_mask == 255) >= 8
        deep_bad = int(np.sum(feather_mask[deep] != 255)) if np.any(deep) else 0
        if deep_bad:
            deep_note = f", {deep_bad} deep-interior feather pixels are not 255"
        else:
            deep_note = ""

        hard_ok = hard_opaque == 0 and hard_green == 0
        feather_ok = feather_opaque == 0 and feather_green == 0 and deep_bad == 0
        if hard_ok:
            print(f"frame {index} hard: PASS")
        else:
            print(f"frame {index} hard: FAIL, {hard_opaque} opaque pixels differ, {hard_green} green pixels differ")
        if feather_ok:
            print(f"frame {index} feather: PASS")
        else:
            print(
                f"frame {index} feather: FAIL, {feather_opaque} opaque pixels differ, "
                f"{feather_green} green pixels differ{deep_note}"
            )
        if not hard_ok or not feather_ok:
            failures.append(index)
        records.append(
            {
                "frame": index,
                "hard_opaque_diff": hard_opaque,
                "hard_green_diff": hard_green,
                "feather_opaque_diff": feather_opaque,
                "feather_green_diff": feather_green,
                "feather_deep_not_255": deep_bad,
                "hard": "PASS" if hard_ok else "FAIL",
                "feather": "PASS" if feather_ok else "FAIL",
            }
        )

    summary = "PASS" if not failures else "FAIL"
    summary_line = (
        f"pixel-equality summary: {summary} "
        f"({N_FRAMES * 2} frame-checks, {len(failures)} failed frames)"
    )
    print(summary_line)
    payload = {
        "summary": summary_line,
        "result": summary,
        "failed_frames": failures,
        "frames": records,
    }
    text_lines = [summary_line]
    for record in records:
        text_lines.append(
            f"frame {record['frame']} hard: {record['hard']} "
            f"opaque_diff={record['hard_opaque_diff']} green_diff={record['hard_green_diff']}"
        )
        text_lines.append(
            f"frame {record['frame']} feather: {record['feather']} "
            f"opaque_diff={record['feather_opaque_diff']} green_diff={record['feather_green_diff']} "
            f"deep_not_255={record['feather_deep_not_255']}"
        )
    (RESULTS / "pixel_equality.txt").write_text("\n".join(text_lines) + "\n", encoding="utf-8")
    (RESULTS / "pixel_equality.json").write_text(json.dumps(jsonable(payload), indent=2) + "\n", encoding="utf-8")
    if failures:
        die(
            summary_line,
            f"failed frames: {failures[:20]}",
        )


if __name__ == "__main__":
    main()
