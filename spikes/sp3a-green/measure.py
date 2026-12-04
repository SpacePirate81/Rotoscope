"""Measure background purity, fringe, interior fidelity, rim bleed, and thin lines."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from common import (
    FRINGE_BANDS,
    LINE_WIDTHS,
    N_FRAMES,
    RESULTS,
    RIM_BANDS,
    WORK,
    die,
    duration_seconds,
    euclidean_to_green,
    frame_name,
    g_excess,
    in_band,
    jsonable,
    load_png,
)
from scene import COLOR_NAMES, LINES

COLOR_ORDER = ("all", "white", "grey", "dark", "skin", "red", "blue", "near_green")
LINE_COLOR = {spec["width"]: spec["name"] for spec in LINES}

CSV_COLUMNS = [
    "variant",
    "metric",
    "band",
    "color",
    "count",
    "mean",
    "max",
    "p95",
    "p99",
    "pct_within_2",
    "pct_within_4",
    "pct_within_8",
    "pct_within_16",
    "pct_gt_5",
    "pct_gt_10",
    "pct_gt_20",
    "psnr",
    "psnr_r",
    "psnr_g",
    "psnr_b",
    "mean_abs_r",
    "mean_abs_g",
    "mean_abs_b",
    "p99_abs_r",
    "p99_abs_g",
    "p99_abs_b",
    "max_abs_r",
    "max_abs_g",
    "max_abs_b",
    "center_closer_pct",
    "center_closer_than_green",
    "file_size_bytes",
    "file_size_mb",
    "bitrate_kbps",
    "stamp",
]


def filled_shape(mask: np.ndarray, line_width: np.ndarray, text: np.ndarray) -> np.ndarray:
    """Filled subject shapes only. Thin lines and the small text are separate."""
    return (mask == 255) & (line_width == 0) & (text == 0)


def percentile_from_hist(hist: np.ndarray, q: float) -> float | None:
    """NumPy's linear percentile, computed from an integer histogram."""
    total = int(hist.sum())
    if total == 0:
        return None
    if total == 1:
        return float(int(np.argmax(hist)))
    index = (q / 100.0) * (total - 1)
    low = int(math.floor(index))
    high = int(math.ceil(index))

    def value_at(rank: int) -> int:
        seen = 0
        for value, count in enumerate(hist):
            seen += int(count)
            if seen > rank:
                return value
        return len(hist) - 1

    low_value = value_at(low)
    high_value = value_at(high)
    if low == high:
        return float(low_value)
    fraction = index - low
    return low_value * (1.0 - fraction) + high_value * fraction


def blank_row() -> dict[str, str]:
    return {column: "na" for column in CSV_COLUMNS}


def csv_num(value) -> str:
    if value is None:
        return "na"
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return "na"
        if math.isinf(number):
            return "inf"
        return f"{number:.6f}"
    return str(value)


class DistStats:
    def __init__(self) -> None:
        self.count = 0
        self.sum = 0.0
        self.max = 0.0
        self.within = {2: 0, 4: 0, 8: 0, 16: 0}

    def add(self, distances: np.ndarray) -> None:
        if distances.size == 0:
            return
        self.count += int(distances.size)
        self.sum += float(distances.sum())
        self.max = max(self.max, float(distances.max()))
        for threshold in self.within:
            self.within[threshold] += int(np.count_nonzero(distances <= threshold))

    def as_dict(self) -> dict:
        if self.count == 0:
            return {"count": 0, "mean": None, "max": None,
                    "pct_within_2": None, "pct_within_4": None, "pct_within_8": None, "pct_within_16": None}
        return {
            "count": self.count,
            "mean": self.sum / self.count,
            "max": self.max,
            "pct_within_2": 100.0 * self.within[2] / self.count,
            "pct_within_4": 100.0 * self.within[4] / self.count,
            "pct_within_8": 100.0 * self.within[8] / self.count,
            "pct_within_16": 100.0 * self.within[16] / self.count,
        }


class ChannelStats:
    def __init__(self) -> None:
        self.count = 0
        self.sum_abs = np.zeros(3, dtype=np.float64)
        self.max_abs = np.zeros(3, dtype=np.int64)
        self.sse = np.zeros(3, dtype=np.float64)
        self.hist = np.zeros((3, 256), dtype=np.int64)

    def add(self, source: np.ndarray, decoded: np.ndarray) -> None:
        if source.size == 0:
            return
        delta = decoded.astype(np.int16) - source.astype(np.int16)
        absolute = np.abs(delta)
        self.count += int(absolute.shape[0])
        self.sum_abs += absolute.sum(axis=0)
        self.max_abs = np.maximum(self.max_abs, absolute.max(axis=0))
        self.sse += np.square(delta.astype(np.float64)).sum(axis=0)
        for channel in range(3):
            self.hist[channel] += np.bincount(absolute[:, channel].astype(np.int64), minlength=256)

    def as_dict(self) -> dict:
        if self.count == 0:
            return {"count": 0}
        mean_abs = self.sum_abs / self.count
        p99 = [percentile_from_hist(self.hist[channel], 99) for channel in range(3)]

        def psnr(sse: float, count: int):
            if count == 0:
                return None
            mse = sse / count
            if mse == 0:
                return "inf"
            return 10.0 * math.log10((255.0 ** 2) / mse)

        overall_sse = float(self.sse.sum())
        return {
            "count": self.count,
            "mean_abs": {"r": float(mean_abs[0]), "g": float(mean_abs[1]), "b": float(mean_abs[2])},
            "p99_abs": {"r": p99[0], "g": p99[1], "b": p99[2]},
            "max_abs": {"r": int(self.max_abs[0]), "g": int(self.max_abs[1]), "b": int(self.max_abs[2])},
            "psnr": psnr(overall_sse, self.count * 3),
            "psnr_r": psnr(float(self.sse[0]), self.count),
            "psnr_g": psnr(float(self.sse[1]), self.count),
            "psnr_b": psnr(float(self.sse[2]), self.count),
            "mse": overall_sse / (self.count * 3),
        }


class ValueStats:
    def __init__(self) -> None:
        self.parts: list[np.ndarray] = []
        self.count = 0
        self.sum = 0.0

    def add(self, values: np.ndarray) -> None:
        flat = np.asarray(values, dtype=np.float64).ravel()
        if flat.size == 0:
            return
        self.parts.append(flat.astype(np.float32))
        self.count += int(flat.size)
        self.sum += float(flat.sum())

    def as_dict(self) -> dict:
        if self.count == 0:
            return {"count": 0, "mean": None, "p95": None, "pct_gt_5": None, "pct_gt_10": None, "pct_gt_20": None}
        array = np.concatenate(self.parts)
        return {
            "count": self.count,
            "mean": self.sum / self.count,
            "p95": float(np.percentile(array, 95, method="linear")),
            "pct_gt_5": 100.0 * float(np.mean(array > 5)),
            "pct_gt_10": 100.0 * float(np.mean(array > 10)),
            "pct_gt_20": 100.0 * float(np.mean(array > 20)),
        }


class CloserStats:
    def __init__(self) -> None:
        self.total = 0
        self.closer = 0

    def add(self, decoded: np.ndarray, source: np.ndarray) -> None:
        if decoded.size == 0:
            return
        green = np.array([0.0, 255.0, 0.0])
        to_source = np.linalg.norm(decoded.astype(np.float64) - source.astype(np.float64), axis=1)
        to_green = np.linalg.norm(decoded.astype(np.float64) - green, axis=1)
        self.total += int(to_source.size)
        self.closer += int(np.sum(to_source < to_green))

    def as_dict(self) -> dict:
        if self.total == 0:
            return {"count": 0, "center_closer_pct": None, "center_closer_than_green": None}
        pct = 100.0 * self.closer / self.total
        return {
            "count": self.total,
            "center_closer_pct": pct,
            "center_closer_than_green": self.closer == self.total,
        }


def _new_variant_stats() -> dict:
    return {
        "background": DistStats(),
        "fringe": {band: DistStats() for band in FRINGE_BANDS},
        "interior": ChannelStats(),
        "rim": {(band, color): ValueStats() for band in RIM_BANDS for color in COLOR_ORDER},
        "thin": {(width, band): ValueStats() for width in LINE_WIDTHS for band in ("all", *RIM_BANDS)},
        "closer": {width: CloserStats() for width in LINE_WIDTHS},
    }


def _require(count: int, label: str) -> None:
    if count <= 0:
        die(f"A required measurement has no pixels: {label}.", f"count={count}")


def _flatten_variant(variant_id: str, stats: dict, stamp: str) -> dict:
    background = stats["background"].as_dict()
    _require(background["count"], f"{variant_id} background")
    fringe = {}
    for band, acc in stats["fringe"].items():
        fringe[str(band)] = acc.as_dict()
        _require(fringe[str(band)]["count"], f"{variant_id} fringe d_out={band}")
    interior = stats["interior"].as_dict()
    _require(interior["count"], f"{variant_id} interior")
    rim = {}
    for band in RIM_BANDS:
        rim[str(band)] = {}
        for color in COLOR_ORDER:
            rim[str(band)][color] = stats["rim"][(band, color)].as_dict()
            _require(rim[str(band)][color]["count"], f"{variant_id} rim d_in={band} {color}")
    thin = {}
    for width in LINE_WIDTHS:
        bands = {}
        for band in RIM_BANDS:
            bands[str(band)] = stats["thin"][(width, band)].as_dict()
        all_band = stats["thin"][(width, "all")].as_dict()
        closer = stats["closer"][width].as_dict()
        _require(all_band["count"], f"{variant_id} thin line {width}")
        _require(closer["count"], f"{variant_id} thin line {width} center")
        thin[str(width)] = {
            "color": LINE_COLOR[width],
            "all": all_band,
            "bands": bands,
            "center_closer_pct": closer["center_closer_pct"],
            "center_closer_than_green": closer["center_closer_than_green"],
            "center_count": closer["count"],
        }
    mp4 = WORK / "mp4" / f"{variant_id}.mp4"
    if not mp4.is_file():
        die(f"{variant_id}: the encoded MP4 is missing.", str(mp4))
    size_bytes = mp4.stat().st_size
    duration = duration_seconds(N_FRAMES)
    file_info = {
        "bytes": size_bytes,
        "mb": size_bytes / 1_000_000,
        "bitrate_kbps": (size_bytes * 8 / duration) / 1000.0,
        "duration_s": duration,
    }
    return {
        "background": background,
        "fringe": fringe,
        "interior": interior,
        "rim": rim,
        "thin_lines": thin,
        "file": file_info,
        "stamp": stamp,
    }


def _csv_rows(variant_id: str, payload: dict, stamp: str) -> list[dict[str, str]]:
    rows = []

    def add(metric: str, band: str, color: str, **values) -> None:
        row = blank_row()
        row["variant"] = variant_id
        row["metric"] = metric
        row["band"] = band
        row["color"] = color
        row["stamp"] = stamp
        for key, value in values.items():
            row[key] = csv_num(value)
        if any(cell == "" for cell in row.values()):
            die("A results.csv row has a blank cell.", f"{variant_id} {metric} {band} {color}")
        rows.append(row)

    background = payload["background"]
    add(
        "background_purity",
        "d_out>=8",
        "all",
        count=background["count"],
        mean=background["mean"],
        max=background["max"],
        pct_within_2=background["pct_within_2"],
        pct_within_4=background["pct_within_4"],
        pct_within_8=background["pct_within_8"],
        pct_within_16=background["pct_within_16"],
    )
    for band, stats in payload["fringe"].items():
        add(
            "fringe_purity",
            band,
            "all",
            count=stats["count"],
            mean=stats["mean"],
            max=stats["max"],
            pct_within_2=stats["pct_within_2"],
            pct_within_4=stats["pct_within_4"],
            pct_within_8=stats["pct_within_8"],
            pct_within_16=stats["pct_within_16"],
        )
    interior = payload["interior"]
    add(
        "interior_fidelity",
        "d_in>=8",
        "all",
        count=interior["count"],
        psnr=interior["psnr"],
        psnr_r=interior["psnr_r"],
        psnr_g=interior["psnr_g"],
        psnr_b=interior["psnr_b"],
        mean_abs_r=interior["mean_abs"]["r"],
        mean_abs_g=interior["mean_abs"]["g"],
        mean_abs_b=interior["mean_abs"]["b"],
        p99_abs_r=interior["p99_abs"]["r"],
        p99_abs_g=interior["p99_abs"]["g"],
        p99_abs_b=interior["p99_abs"]["b"],
        max_abs_r=interior["max_abs"]["r"],
        max_abs_g=interior["max_abs"]["g"],
        max_abs_b=interior["max_abs"]["b"],
    )
    for band, colors in payload["rim"].items():
        for color, stats in colors.items():
            add(
                "rim_bleed",
                band,
                color,
                count=stats["count"],
                mean=stats["mean"],
                p95=stats["p95"],
                pct_gt_5=stats["pct_gt_5"],
                pct_gt_10=stats["pct_gt_10"],
                pct_gt_20=stats["pct_gt_20"],
            )
    for width, stats in payload["thin_lines"].items():
        add(
            "thin_line",
            "all",
            stats["color"],
            count=stats["all"]["count"],
            mean=stats["all"]["mean"],
            p95=stats["all"]["p95"],
            pct_gt_5=stats["all"]["pct_gt_5"],
            pct_gt_10=stats["all"]["pct_gt_10"],
            pct_gt_20=stats["all"]["pct_gt_20"],
            center_closer_pct=stats["center_closer_pct"],
            center_closer_than_green=stats["center_closer_than_green"],
        )
        for band, band_stats in stats["bands"].items():
            add(
                "thin_line",
                band,
                stats["color"],
                count=band_stats["count"],
                mean=band_stats["mean"],
                p95=band_stats["p95"],
                pct_gt_5=band_stats["pct_gt_5"],
                pct_gt_10=band_stats["pct_gt_10"],
                pct_gt_20=band_stats["pct_gt_20"],
            )
    file_info = payload["file"]
    add(
        "file",
        "all",
        "all",
        count=N_FRAMES,
        file_size_bytes=file_info["bytes"],
        file_size_mb=file_info["mb"],
        bitrate_kbps=file_info["bitrate_kbps"],
    )
    return rows


def _worst_p95(measurements: dict, variant_id: str, band: str) -> float:
    values = []
    for color in ("white", "red", "near_green"):
        value = measurements[variant_id]["rim"][band][color]["p95"]
        if value is None:
            die(f"{variant_id} rim d_in={band} {color} has no p95.", "missing measurement")
        values.append(float(value))
    return max(values)


def _psnr_sort_value(measurements: dict, variant_id: str) -> float:
    value = measurements[variant_id]["interior"]["psnr"]
    if value == "inf":
        return 999.0
    return float(value)


def choose_variant(measurements: dict) -> str:
    """Lowest worst d_in=1 p95 among V1, V2, and V3. Higher PSNR breaks a tie."""
    candidates = ("V1", "V2", "V3")
    ordered = sorted(
        candidates,
        key=lambda variant_id: (_worst_p95(measurements, variant_id, "1"), -_psnr_sort_value(measurements, variant_id)),
    )
    return ordered[0]


def recommend(measurements: dict) -> str:
    """INFERENCE for Grok² and Wil. Not a decision."""
    chosen = choose_variant(measurements)

    def worst_p95(variant_id: str, band: str) -> float:
        return _worst_p95(measurements, variant_id, band)

    def bg_mean(variant_id: str) -> float:
        return float(measurements[variant_id]["background"]["mean"])

    def psnr(variant_id: str):
        return measurements[variant_id]["interior"]["psnr"]

    lines = [
        "INFERENCE (not a decision; Grok² and Wil accept or change this):",
        "",
        "How the number was chosen:",
        "- V4 (yuv444p, High 4:4:4) is measured only. PowerDirector support is UNCONFIRMED.",
        "- V5 (yuv420p, full range) is reported separately because player support may vary.",
        "- Among V1, V2, and V3 (yuv420p, tv range, preset medium), the score is the worst",
        "  95th percentile of delta G_excess at d_in = 1 among white, red, and near-green.",
        "  Lower is better. Interior PSNR breaks a tie.",
        f"- Proposed default encode: {chosen}.",
        "",
        "Scores (worst d_in=1 p95 of white, red, near-green; background mean distance; interior PSNR):",
    ]
    for variant_id in ("V1", "V1F", "V2", "V3", "V4", "V5"):
        lines.append(
            f"- {variant_id}: worst d_in=1 p95 {worst_p95(variant_id, '1'):.3f}, "
            f"worst d_in=2 p95 {worst_p95(variant_id, '2'):.3f}, "
            f"background mean {bg_mean(variant_id):.3f}, "
            f"interior PSNR {psnr(variant_id)}"
        )
    chosen_p95 = worst_p95(chosen, "1")
    chosen_bg = bg_mean(chosen)
    chosen_psnr = psnr(chosen)
    psnr_limit = "inf" if chosen_psnr == "inf" else f"{float(chosen_psnr) - 1.0:.2f}"
    lines.extend(
        [
            "",
            f"Proposed MP4 closeness tolerance, from {chosen} on this synthetic clip only:",
            f"- Background (d_out >= 8): mean Euclidean distance from (0, 255, 0) <= {chosen_bg + 0.5:.2f}.",
            f"- Interior (d_in >= 8): PSNR >= {psnr_limit} dB (1 dB under the measured {chosen} figure).",
            f"- Rim, d_in = 1, each of white, red, and near-green: delta G_excess 95th percentile <= {chosen_p95 + 2.0:.2f}.",
            "These bars are the measured synthetic figures plus a small pad. Real footage may differ.",
            "Whether a 1 px edge shrink is warranted waits on Wil's PowerDirector check of the d_in = 1 band.",
            "That choice is open. Wil decides after he sees the keyed clips. Edge shrink would change only the matte.",
            "",
            "V1F's rim numbers include the feather blend as well as the codec, because the comparison is decoded versus source.",
            "The SP3(b) control-number files are still the V1 and V1F encodes. "
            + (
                f"An extra looped file for {chosen} is made as well."
                if chosen != "V1"
                else "The recommendation matches V1, so no extra encode is added."
            ),
            "libx264 is GPL. Whether that is commercial-safe for this use is INFERENCE for Grok². It is not settled.",
            "These synthetic files do not close roadmap done-checklist item 25 or the Phase 4 PowerDirector gate.",
            "D8 (real versus synthetic source footage) is still open. Wil decides. This spike uses synthetic frames only.",
        ]
    )
    return "\n".join(lines) + "\n"


def headline_markdown(measurements: dict) -> str:
    header = (
        "| variant | bg mean | white d1 mean | white d1 p95 | white d2 mean | white d2 p95 "
        "| red d1 mean | red d1 p95 | red d2 mean | red d2 p95 "
        "| near-green d1 mean | near-green d1 p95 | near-green d2 mean | near-green d2 p95 | interior PSNR |"
    )
    sep = "|" + "---|" * 15
    lines = ["# SP3a headline numbers", "", header, sep]
    for variant_id, payload in measurements.items():
        def rim(band: str, color: str, field: str) -> str:
            value = payload["rim"][band][color][field]
            return f"{float(value):.3f}"

        psnr = payload["interior"]["psnr"]
        psnr_text = psnr if isinstance(psnr, str) else f"{float(psnr):.3f}"
        lines.append(
            "| {v} | {bg:.3f} | {w1m} | {w1p} | {w2m} | {w2p} | {r1m} | {r1p} | {r2m} | {r2p} | {n1m} | {n1p} | {n2m} | {n2p} | {psnr} |".format(
                v=variant_id,
                bg=float(payload["background"]["mean"]),
                w1m=rim("1", "white", "mean"),
                w1p=rim("1", "white", "p95"),
                w2m=rim("2", "white", "mean"),
                w2p=rim("2", "white", "p95"),
                r1m=rim("1", "red", "mean"),
                r1p=rim("1", "red", "p95"),
                r2m=rim("2", "red", "mean"),
                r2p=rim("2", "red", "p95"),
                n1m=rim("1", "near_green", "mean"),
                n1p=rim("1", "near_green", "p95"),
                n2m=rim("2", "near_green", "mean"),
                n2p=rim("2", "near_green", "p95"),
                psnr=psnr_text,
            )
        )
    lines.append("")
    lines.append("Distances are Euclidean RGB from (0, 255, 0). Rim figures are signed delta G_excess. PSNR is dB.")
    lines.append("")
    return "\n".join(lines)


def definitions() -> dict:
    return {
        "d_in": "Euclidean distance to the nearest hard-mask background pixel, inside the subject.",
        "d_out": "Euclidean distance to the nearest hard-mask subject pixel, outside the subject.",
        "band_k": "k - 0.5 <= distance < k + 0.5",
        "background": "outside pixels with d_out >= 8",
        "fringe": "outside pixels in d_out bands 1, 2, 3, and 4",
        "interior": "inside pixels with d_in >= 8, compared with the source",
        "rim_color": "filled shapes only, not the thin lines and not the small SP3a text, split by subject color, plus all",
        "thin_lines": "the 1, 2, and 4 px lines only; center closer uses a strict less-than against pure green",
        "g_excess": "G - (R + B) / 2",
        "delta_g_excess": "G_excess(decoded) - G_excess(source)",
        "percent": "0 to 100",
        "percentile": "NumPy linear percentile",
        "psnr": "10 * log10(255^2 / MSE), overall and per channel, over interior pixels",
        "v1f": "V1F uses the feathered composite, but distances are still the hard mask and the reference is still the source",
        "file_size_mb": "bytes / 1_000_000",
        "preset": "preset medium on every variant",
        "v5_pix_fmt": "The command asks for yuv420p and range pc. This ffmpeg tags the file yuvj420p with color_range pc. The samples are full-range 4:2:0.",
    }


def main() -> None:
    stamp_path = RESULTS / "stamp.json"
    if not stamp_path.is_file():
        die("The version stamp file is missing, so measure did not start.", str(stamp_path))
    stamp_payload = json.loads(stamp_path.read_text(encoding="utf-8"))
    stamp = f"{stamp_payload['git']}_{stamp_payload['time']}"
    commands_path = RESULTS / "commands.json"
    if not commands_path.is_file():
        die("commands.json is missing, so there is nothing to measure.", str(commands_path))
    variant_ids = list(json.loads(commands_path.read_text(encoding="utf-8")).keys())
    stats = {variant_id: _new_variant_stats() for variant_id in variant_ids}

    for index in range(N_FRAMES):
        name = frame_name(index)
        source = load_png(WORK / "source" / name)
        mask = load_png(WORK / "mask_hard" / name)
        color_id = load_png(WORK / "color_id" / name)
        line_width = load_png(WORK / "line_width" / name)
        line_center = load_png(WORK / "line_center" / name)
        text = load_png(WORK / "text" / name)
        inside = mask == 255
        outside = mask == 0
        d_in = distance_transform_edt(inside)
        d_out = distance_transform_edt(outside)
        filled = filled_shape(mask, line_width, text)
        source_excess = g_excess(source)
        for variant_id in variant_ids:
            decoded = load_png(WORK / "decoded" / variant_id / name)
            if decoded.shape != source.shape:
                die(
                    f"{variant_id} frame {index} decoded size does not match the source.",
                    f"decoded={decoded.shape} source={source.shape}",
                )
            delta = g_excess(decoded) - source_excess
            acc = stats[variant_id]
            background_sel = outside & (d_out >= 8)
            acc["background"].add(euclidean_to_green(decoded[background_sel]))
            for band in FRINGE_BANDS:
                sel = outside & in_band(d_out, band)
                acc["fringe"][band].add(euclidean_to_green(decoded[sel]))
            interior_sel = inside & (d_in >= 8)
            acc["interior"].add(source[interior_sel], decoded[interior_sel])
            for band in RIM_BANDS:
                band_sel = filled & in_band(d_in, band)
                acc["rim"][(band, "all")].add(delta[band_sel])
                for cid, color_name in COLOR_NAMES.items():
                    acc["rim"][(band, color_name)].add(delta[band_sel & (color_id == cid)])
            for width in LINE_WIDTHS:
                line_sel = line_width == width
                acc["thin"][(width, "all")].add(delta[line_sel])
                for band in RIM_BANDS:
                    acc["thin"][(width, band)].add(delta[line_sel & in_band(d_in, band)])
                center_sel = (line_center == 255) & line_sel
                acc["closer"][width].add(decoded[center_sel], source[center_sel])
        if index % 10 == 0 or index == N_FRAMES - 1:
            print(f"measured frame {index}")

    measurements = {}
    rows = []
    for variant_id in variant_ids:
        measurements[variant_id] = _flatten_variant(variant_id, stats[variant_id], stamp)
        rows.extend(_csv_rows(variant_id, measurements[variant_id], stamp))

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {"definitions": definitions(), "variants": measurements}
    (RESULTS / "measurements.json").write_text(json.dumps(jsonable(payload), indent=2) + "\n", encoding="utf-8")
    with (RESULTS / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    text = recommend(measurements)
    (RESULTS / "RECOMMENDATION.txt").write_text(text, encoding="utf-8")
    (RESULTS / "chosen.txt").write_text(choose_variant(measurements) + "\n", encoding="utf-8")
    (RESULTS / "headline.md").write_text(headline_markdown(measurements), encoding="utf-8")
    print(headline_markdown(measurements))
    print(text)


if __name__ == "__main__":
    main()
