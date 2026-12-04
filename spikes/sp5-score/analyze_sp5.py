"""Gate numbers and PNGs for S5-SYN. Thresholds stay PROPOSED."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pictures import FONT_PATH, _font, plot_scores

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out" / "S5-SYN"
PROPOSED_AUC = 0.95
PROPOSED_FRAMES = 3
PROPOSED_NOTE = "PROPOSED. Grok² has not accepted or changed this number."


def _load(name: str):
    path = OUT / name
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    raise ValueError(path)


def auc(visible: list[float], hidden: list[float]) -> float | None:
    """Probability a visible frame scores higher than a hidden frame. Ties count half."""
    if not visible or not hidden:
        return None
    wins = 0.0
    total = 0
    for high in visible:
        for low in hidden:
            total += 1
            if high > low:
                wins += 1.0
            elif high == low:
                wins += 0.5
    return wins / total


def _stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": float(sum(values) / len(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _candidate(hidden: list[float], visible: list[float]) -> dict | None:
    """A lower value is treated as the hidden side. This is a candidate, not a decision."""
    if not hidden or not visible:
        return None
    values = sorted(set(hidden + visible))
    cuts = [values[0] - 1.0]
    for left, right in zip(values, values[1:]):
        cuts.append((left + right) / 2.0)
    cuts.append(values[-1] + 1.0)
    best = None
    for cut in cuts:
        true_hidden = sum(value < cut for value in hidden) / len(hidden)
        true_visible = sum(value >= cut for value in visible) / len(visible)
        score = true_hidden + true_visible - 1.0
        if best is None or score > best["youden_j"]:
            best = {
                "threshold": cut,
                "youden_j": score,
                "hidden_recall": true_hidden,
                "visible_recall": true_visible,
                "rule": "predict hidden when the signal is below the threshold",
                "status": "candidate",
            }
    return best


def _by_label(rows: list[dict], key: str) -> dict:
    grouped = {"hidden": [], "visible": [], "partial": []}
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        grouped[row["label"]].append(float(value))
    return {label: _stats(values) for label, values in grouped.items()}


def _values(rows: list[dict], key: str, label: str) -> list[float]:
    return [float(row[key]) for row in rows if row["label"] == label and row.get(key) is not None]


def _dip_report(rows: list[dict], intervals: list[list[int]], labels: list[str]) -> list[dict]:
    by_frame = {int(row["frame"]): row["object_score"] for row in rows}
    reports = []
    for start, end in intervals:
        drop = None
        for frame in range(0, end + 1):
            score = by_frame.get(frame)
            previous = by_frame.get(frame - 1) if frame else None
            if score is None:
                continue
            if score < 0 and (previous is None or previous >= 0):
                drop = frame
        back = None
        if drop is not None:
            for frame in range(drop + 1, len(labels)):
                score = by_frame.get(frame)
                if score is not None and score >= 0:
                    back = frame
                    break
        visible_again = None
        for frame in range(end + 1, len(labels)):
            if labels[frame] == "visible":
                visible_again = frame
                break
        lag_start = None if drop is None else drop - start
        lag_end = None if back is None or visible_again is None else back - visible_again
        passed = (
            lag_start is not None
            and abs(lag_start) <= PROPOSED_FRAMES
            and lag_end is not None
            and lag_end <= PROPOSED_FRAMES
        )
        reports.append(
            {
                "hidden_start": start,
                "hidden_end": end,
                "first_frame_below_0": drop,
                "first_frame_back_at_or_above_0": back,
                "first_fully_visible_after": visible_again,
                "lag_frames": lag_start,
                "return_lag_frames": lag_end,
                "verdict": "PASS" if passed else "FAIL",
                "threshold_status": PROPOSED_NOTE,
            }
        )
    return reports


def _outline(mask: np.ndarray) -> np.ndarray:
    up = np.zeros_like(mask)
    up[1:] = mask[:-1]
    down = np.zeros_like(mask)
    down[:-1] = mask[1:]
    left = np.zeros_like(mask)
    left[:, 1:] = mask[:, :-1]
    right = np.zeros_like(mask)
    right[:, :-1] = mask[:, 1:]
    return (mask != up) | (mask != down) | (mask != left) | (mask != right)


def contact_sheet(path: Path, rows_by_track: dict, intervals: list[list[int]], labels: list[str]) -> None:
    scores = {int(row["frame"]): row["object_score"] for row in rows_by_track["1"]}
    tiles = []
    for start, end in intervals:
        frames = list(range(max(0, start - 5), min(len(labels), end + 6)))
        tiles.append((start, end, frames))
    tile_w, tile_h = 320, 180
    caption_h = 64
    columns = 6
    gap = 8
    header = 56
    rows_needed = sum((len(frames) + columns - 1) // columns + 1 for _s, _e, frames in tiles)
    width = columns * tile_w + (columns + 1) * gap
    height = header + rows_needed * (tile_h + caption_h + gap) + 40
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = _font(22, bold=True)
    small = _font(18)
    draw.text((gap, 12), "S5-SYN contact sheet. Words: hidden, visible, partial.", font=font, fill=(0, 0, 0))
    y = header
    for start, end, frames in tiles:
        draw.text((gap, y), f"hidden interval frames {start} to {end}", font=font, fill=(0, 0, 0))
        y += 36
        for index, frame in enumerate(frames):
            column = index % columns
            if index > 0 and column == 0:
                y += tile_h + caption_h + gap
            x = gap + column * (tile_w + gap)
            frame_image = Image.open(OUT / "frames" / f"{frame:05d}.jpg").convert("RGB")
            frame_image = frame_image.resize((tile_w, tile_h), Image.Resampling.BOX)
            mask = np.array(Image.open(OUT / "masks" / "1" / f"{frame:05d}.png")) > 0
            mask = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize((tile_w, tile_h), Image.Resampling.NEAREST)) > 0
            edge = _outline(mask)
            halo = edge
            pixels = np.array(frame_image)
            ys, xs = np.nonzero(halo)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy = np.clip(ys + dy, 0, tile_h - 1)
                    xx = np.clip(xs + dx, 0, tile_w - 1)
                    pixels[yy, xx] = (255, 255, 255)
            pixels[ys, xs] = (0, 0, 0)
            sheet.paste(Image.fromarray(pixels, mode="RGB"), (x, y))
            label = labels[frame]
            score = scores.get(frame)
            score_text = "missing" if score is None else f"{score:.2f}"
            draw.rectangle([x, y + tile_h, x + tile_w, y + tile_h + caption_h], fill=(255, 255, 255), outline=(0, 0, 0))
            draw.text((x + 6, y + tile_h + 4), f"frame {frame}", font=small, fill=(0, 0, 0))
            draw.text((x + 6, y + tile_h + 28), f"{label}  score {score_text}", font=font, fill=(0, 0, 0))
        y += tile_h + caption_h + gap + 16
    sheet.save(path)


def control_flags(path: Path, frames: list[int], scores: dict[int, float]) -> None:
    if not frames:
        return
    tile_w, tile_h = 320, 180
    caption_h = 64
    columns = min(6, len(frames))
    gap = 8
    rows = (len(frames) + columns - 1) // columns
    width = columns * tile_w + (columns + 1) * gap
    height = 56 + rows * (tile_h + caption_h + gap)
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = _font(22, bold=True)
    draw.text((gap, 12), "S5-SYN control track frames that are not above 0", font=font, fill=(0, 0, 0))
    for index, frame in enumerate(frames):
        column = index % columns
        row = index // columns
        x = gap + column * (tile_w + gap)
        y = 56 + row * (tile_h + caption_h + gap)
        image = Image.open(OUT / "frames" / f"{frame:05d}.jpg").convert("RGB").resize((tile_w, tile_h), Image.Resampling.BOX)
        sheet.paste(image, (x, y))
        draw.text((x + 6, y + tile_h + 8), f"frame {frame}  score {scores[frame]:.2f}", font=font, fill=(0, 0, 0))
    sheet.save(path)


def analyze() -> dict:
    if not FONT_PATH.is_file():
        raise FileNotFoundError(FONT_PATH)
    metrics = _load("metrics.json")["frames"]
    truth = _load("truth_S5-SYN.json")
    nothing = _load("reader_changes_nothing.json")
    run_log = _load("run_log.json")
    by_track = {"1": [], "2": []}
    for row in metrics:
        by_track[str(row["track"])].append(row)
    for track in ("1", "2"):
        by_track[track].sort(key=lambda row: int(row["frame"]))

    def pack(track: str) -> dict:
        rows = by_track[track]
        labels = truth["tracks"][track]["labels"]
        missing = [row["frame"] for row in rows if row["object_score"] is None]
        nan = [row["frame"] for row in rows if isinstance(row["object_score"], float) and row["object_score"] != row["object_score"]]
        present = [row for row in rows if row["object_score"] is not None and row["object_score"] == row["object_score"]]
        score_auc = auc(_values(present, "object_score", "visible"), _values(present, "object_score", "hidden"))
        report = {
            "frames_read": len(rows),
            "frames_missing": missing,
            "frames_nan": nan,
            "auc": {
                "object_score": score_auc,
                "area_change": auc(_values(rows, "area_change", "visible"), _values(rows, "area_change", "hidden")),
                "iou_prev": auc(_values(rows, "iou_prev", "visible"), _values(rows, "iou_prev", "hidden")),
                "edge_certainty": auc(_values(rows, "edge_certainty", "visible"), _values(rows, "edge_certainty", "hidden")),
            },
            "object_score_by_label": _by_label(rows, "object_score"),
            "area_change_by_label": _by_label(rows, "area_change"),
            "iou_prev_by_label": _by_label(rows, "iou_prev"),
            "edge_certainty_by_label": _by_label(rows, "edge_certainty"),
            "candidates": {
                "object_score": _candidate(_values(present, "object_score", "hidden"), _values(present, "object_score", "visible")),
                "area_change": _candidate(_values(rows, "area_change", "hidden"), _values(rows, "area_change", "visible")),
                "iou_prev": _candidate(_values(rows, "iou_prev", "hidden"), _values(rows, "iou_prev", "visible")),
                "edge_certainty": _candidate(_values(rows, "edge_certainty", "hidden"), _values(rows, "edge_certainty", "visible")),
            },
        }
        hidden_scores = _values(present, "object_score", "hidden")
        visible_scores = _values(present, "object_score", "visible")
        if track == "1":
            dips = _dip_report(rows, truth["hidden_intervals"]["1"], labels)
            report["hidden_intervals"] = dips
            if score_auc is None:
                gate3 = f"FAIL. AUC could not be computed. {PROPOSED_NOTE}"
            elif score_auc >= PROPOSED_AUC:
                gate3 = f"PASS. AUC {score_auc:.4f} is at or above 0.95. {PROPOSED_NOTE}"
            else:
                gate3 = f"FAIL. AUC {score_auc:.4f} is below 0.95. {PROPOSED_NOTE}"
            if dips and all(item["verdict"] == "PASS" for item in dips):
                gate4 = f"PASS. Each hide is within 3 frames. {PROPOSED_NOTE}"
            else:
                gate4 = f"FAIL. A hide is outside 3 frames or the score did not cross 0. {PROPOSED_NOTE}"
            report["gates"] = {"3_separates_hidden": gate3, "4_dips_line_up": gate4}
        else:
            below = [int(row["frame"]) for row in rows if row["object_score"] is None or row["object_score"] <= 0]
            report["frames_not_above_0"] = below
            if below:
                gate5 = f"FAIL. Track B is not above 0 on frames {below}."
            else:
                gate5 = "PASS. Track B stays above 0 on every frame."
            report["gates"] = {"5_no_false_dips": gate5}
        report["hidden_mean"] = None if not hidden_scores else float(sum(hidden_scores) / len(hidden_scores))
        report["visible_mean"] = None if not visible_scores else float(sum(visible_scores) / len(visible_scores))
        return report

    track1 = pack("1")
    track2 = pack("2")
    read_ok = (
        track1["frames_read"] == 240
        and track2["frames_read"] == 240
        and not track1["frames_missing"]
        and not track2["frames_missing"]
        and not track1["frames_nan"]
        and not track2["frames_nan"]
    )
    change_ok = (
        int(nothing["differing_pixels"]) == 0
        and int(nothing.get("png_differing_pixels", 0)) == 0
        and float(nothing["max_logit_difference"]) <= 1e-6
        and nothing.get("score_reader_imported") is False
    )
    edge_hidden = track1["edge_certainty_by_label"]["hidden"]["mean"]
    edge_visible = track1["edge_certainty_by_label"]["visible"]["mean"]
    if edge_hidden is None or edge_visible is None:
        edge_sentence = (
            "INFERENCE: every fully hidden frame has an empty binarized mask, so the edge band is empty and edge certainty is null there. "
            "It cannot be compared with the visible frames on this clip. Whether it stays in roadmap 7.2 is not decided here."
        )
    elif abs(edge_hidden - edge_visible) >= 0.05:
        edge_sentence = (
            f"INFERENCE: edge certainty moves at the occlusion on this clip "
            f"(visible mean {edge_visible:.4f}, hidden mean {edge_hidden:.4f}). "
            "Whether it stays in roadmap 7.2 is not decided here."
        )
    else:
        edge_sentence = (
            f"INFERENCE: edge certainty does not move much at the occlusion on this clip "
            f"(visible mean {edge_visible:.4f}, hidden mean {edge_hidden:.4f}). "
            "Whether it stays in roadmap 7.2 is not decided here."
        )
    gates = {
        "1_read_every_frame": "PASS. Both tracks have a finite score on all 240 frames." if read_ok else "FAIL. A frame is missing a finite score.",
        "2_reader_changes_nothing": "PASS. Binarized masks match and the logit difference is within 1e-6." if change_ok else "FAIL. The reader run and the twin run differ, or the twin imported the reader.",
        "3_separates_hidden": track1["gates"]["3_separates_hidden"],
        "4_dips_line_up": track1["gates"]["4_dips_line_up"],
        "5_no_false_dips": track2["gates"]["5_no_false_dips"],
        "6_wil_truth_check": "not applicable for S5-SYN. Wil's truth check is the T3 contact sheet. T3 was not run in this hand-off.",
    }
    summary = {
        "clip": "S5-SYN",
        "version_stamp": run_log["version_stamp"],
        "proposed_thresholds": {
            "auc_min": PROPOSED_AUC,
            "dip_frames": PROPOSED_FRAMES,
            "status": PROPOSED_NOTE,
        },
        "seconds_per_frame_mean": run_log["seconds_per_frame_mean"],
        "seconds_per_frame_mean_after_first": run_log["seconds_per_frame_mean_after_first"],
        "gates": gates,
        "edge_certainty": edge_sentence,
        "fallback_note": (
            "area_change AUC uses only frames where the previous mask was non-empty, so on this clip it is the two frames that go from a mask to empty. "
            "iou_prev of two empty masks is defined as 1, and the hidden frames are empty after the first one, so a high IoU there is the empty-mask case. "
            "These are measurements, not a decision to keep or drop a signal."
        ),
        "tracks": {"1": track1, "2": track2},
        "reader_changes_nothing": nothing,
        "t3": "not started. This hand-off is S5-SYN only.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def column(track: str, key: str) -> list[float | None]:
        return [row.get(key) for row in by_track[track]]

    hidden_flags = [label == "hidden" for label in truth["tracks"]["1"]["labels"]]
    plot_scores(
        OUT / "plot_S5-SYN.png",
        column("1", "object_score"),
        column("2", "object_score"),
        column("1", "area_share"),
        column("1", "iou_prev"),
        hidden_flags,
    )
    contact_sheet(
        OUT / "contact_S5-SYN.png",
        by_track,
        truth["hidden_intervals"]["1"],
        truth["tracks"]["1"]["labels"],
    )
    below = track2["frames_not_above_0"]
    if below:
        scores = {int(row["frame"]): float(row["object_score"]) for row in by_track["2"] if row["object_score"] is not None}
        control_flags(OUT / "control_flags_S5-SYN.png", [frame for frame in below if frame in scores], scores)
    print("summary gates:", flush=True)
    for key, value in gates.items():
        print(f"  {key}: {value}", flush=True)
    return summary


if __name__ == "__main__":
    try:
        analyze()
    except Exception as exc:
        from errors import die

        die("S5-SYN analysis failed.", exc)
