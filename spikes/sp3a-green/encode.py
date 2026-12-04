"""Encode the six SP3a variants and decode them back to RGB PNGs."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from common import N_FRAMES, RESULTS, WORK, die, jsonable

# Preset medium is named on V1 and V1F. The other rows change CRF, params, format,
# or range, not the preset. Medium is set on every variant so those are the only
# encoder differences. V4's PowerDirector support is UNCONFIRMED; it is measured only.
VARIANTS = (
    {
        "id": "V1",
        "source": "composite_hard",
        "pix_fmt": "yuv420p",
        "range": "tv",
        "crf": "18",
        "preset": "medium",
        "x264_params": None,
        "profile": None,
    },
    {
        "id": "V1F",
        "source": "composite_feather",
        "pix_fmt": "yuv420p",
        "range": "tv",
        "crf": "18",
        "preset": "medium",
        "x264_params": None,
        "profile": None,
    },
    {
        "id": "V2",
        "source": "composite_hard",
        "pix_fmt": "yuv420p",
        "range": "tv",
        "crf": "12",
        "preset": "medium",
        "x264_params": None,
        "profile": None,
    },
    {
        "id": "V3",
        "source": "composite_hard",
        "pix_fmt": "yuv420p",
        "range": "tv",
        "crf": "18",
        "preset": "medium",
        "x264_params": "aq-mode=0:deblock=-2,-2",
        "profile": None,
    },
    {
        "id": "V4",
        "source": "composite_hard",
        "pix_fmt": "yuv444p",
        "range": "tv",
        "crf": "18",
        "preset": "medium",
        "x264_params": None,
        "profile": "high444",
    },
    {
        "id": "V5",
        "source": "composite_hard",
        "pix_fmt": "yuv420p",
        "range": "pc",
        "crf": "18",
        "preset": "medium",
        "x264_params": None,
        "profile": None,
    },
)


def encode_command(input_pattern: str, output_path: str, variant: dict, stamp: str, start_number: int = 0) -> list[str]:
    video_filter = (
        f"scale=out_color_matrix=bt709:out_range={variant['range']},format={variant['pix_fmt']}"
    )
    command = [
        "ffmpeg",
        "-y",
        "-framerate",
        "30000/1001",
        "-start_number",
        str(start_number),
        "-i",
        input_pattern,
        "-vf",
        video_filter,
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        variant["range"],
        "-c:v",
        "libx264",
        "-preset",
        variant["preset"],
        "-crf",
        str(variant["crf"]),
        "-an",
        "-metadata",
        f"comment=SP3a_{stamp}",
    ]
    if variant["profile"]:
        command.extend(["-profile:v", variant["profile"]])
    if variant["x264_params"]:
        command.extend(["-x264-params", variant["x264_params"]])
    command.append(output_path)
    return command


def decode_command(mp4_path: str, output_pattern: str, color_range: str) -> list[str]:
    video_filter = f"scale=in_color_matrix=bt709:in_range={color_range},format=rgb24"
    return [
        "ffmpeg",
        "-y",
        "-i",
        mp4_path,
        "-vf",
        video_filter,
        "-start_number",
        "0",
        output_pattern,
    ]


def run_ffmpeg(command: list[str], label: str) -> None:
    print(f"{label}: {' '.join(command)}")
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raw = (exc.stderr or exc.stdout or str(exc))[-4000:]
        die(f"{label}: ffmpeg failed.", raw)
    except FileNotFoundError as exc:
        die(f"{label}: ffmpeg is not on the path.", exc)


def check_frame_count(folder: Path, expected: int, label: str) -> int:
    missing = [index for index in range(expected) if not (folder / f"{index:05d}.png").is_file()]
    extra = []
    for path in folder.glob("*.png"):
        if not path.stem.isdigit():
            extra.append(path.name)
            continue
        index = int(path.stem)
        if index < 0 or index >= expected:
            extra.append(path.name)
    count = len(list(folder.glob("*.png")))
    if missing or extra or count != expected:
        die(
            f"{label}: FAIL, decoded {count} frames, expected {expected}.",
            f"missing={missing[:8]} extra={extra[:8]}",
        )
    print(f"{label}: {count} frames PASS")
    return count


def encode_and_decode(input_dir: Path, mp4_path: Path, decoded_dir: Path, variant: dict, stamp: str, expected_frames: int) -> dict:
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    if decoded_dir.exists():
        shutil.rmtree(decoded_dir)
    decoded_dir.mkdir(parents=True, exist_ok=True)
    encode_cmd = encode_command(str(input_dir / "%05d.png"), str(mp4_path), variant, stamp)
    run_ffmpeg(encode_cmd, f"{variant['id']} encode")
    decode_cmd = decode_command(str(mp4_path), str(decoded_dir / "%05d.png"), variant["range"])
    run_ffmpeg(decode_cmd, f"{variant['id']} decode")
    count = check_frame_count(decoded_dir, expected_frames, variant["id"])
    return {
        "id": variant["id"],
        "encode": encode_cmd,
        "decode": decode_cmd,
        "frame_count": count,
        "mp4": str(mp4_path),
    }


def probe_stream(path: Path) -> dict:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=pix_fmt,color_space,color_range,color_primaries,color_transfer,profile,width,height",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        die(f"ffprobe failed for {path.name}.", exc.stderr or exc.stdout or exc)
    return json.loads(proc.stdout)["streams"][0]


def _pix_fmt_ok(variant: dict, actual: str) -> bool:
    """Full-range 4:2:0 is tagged yuvj420p by this ffmpeg. The samples are still 4:2:0."""
    if variant["pix_fmt"] == "yuv420p" and variant["range"] == "pc":
        return actual in ("yuv420p", "yuvj420p")
    return actual == variant["pix_fmt"]


def _check_smoke_metadata(smoke_root: Path) -> None:
    for variant in VARIANTS:
        if variant["id"] not in ("V1", "V4", "V5"):
            continue
        stream = probe_stream(smoke_root / f"{variant['id']}.mp4")
        if (
            not _pix_fmt_ok(variant, stream.get("pix_fmt", ""))
            or stream.get("color_range") != variant["range"]
            or stream.get("color_space") != "bt709"
        ):
            die(f"{variant['id']}: smoke file color metadata is not what the command asked for.", json.dumps(stream))
    print(
        "V5 note: this ffmpeg tags full-range 4:2:0 as yuvj420p with color_range pc. "
        "The packet's pix_fmt name is yuv420p. The samples are full range. This is what the encoder wrote."
    )


def smoke() -> None:
    """Tiny encode of every variant. Confirms the commands and the frame count before the 1080p run."""
    from PIL import Image

    smoke_root = WORK / "smoke"
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    hard = smoke_root / "composite_hard"
    feather = smoke_root / "composite_feather"
    hard.mkdir(parents=True)
    feather.mkdir(parents=True)
    for index in range(4):
        image = Image.new("RGB", (32, 32), (200, 30, 30) if index % 2 == 0 else (0, 255, 0))
        image.save(hard / f"{index:05d}.png")
        image.save(feather / f"{index:05d}.png")
    for variant in VARIANTS:
        source = hard if variant["source"] == "composite_hard" else feather
        encode_and_decode(
            source,
            smoke_root / f"{variant['id']}.mp4",
            smoke_root / "decoded" / variant["id"],
            variant,
            "smoke",
            4,
        )
    raw = smoke_root / "one.yuv"
    run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(smoke_root / "V1.mp4"),
            "-vf",
            "select=eq(n\\,1)",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            str(raw),
        ],
        "smoke yuv",
    )
    expected = 32 * 32 * 3 // 2
    if raw.stat().st_size != expected:
        die("The raw YUV smoke frame is the wrong size.", f"bytes={raw.stat().st_size} expected={expected}")
    _check_smoke_metadata(smoke_root)
    shutil.rmtree(smoke_root)
    print("smoke encode: PASS (6 variants, 4 frames each)")


def main() -> None:
    stamp_path = RESULTS / "stamp.json"
    if not stamp_path.is_file():
        die("The version stamp file is missing, so encode did not start.", str(stamp_path))
    stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    stamp_text = f"{stamp['git']}_{stamp['time']}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    commands = {}
    frame_counts = {}
    for variant in VARIANTS:
        record = encode_and_decode(
            WORK / variant["source"],
            WORK / "mp4" / f"{variant['id']}.mp4",
            WORK / "decoded" / variant["id"],
            variant,
            stamp_text,
            N_FRAMES,
        )
        stream = probe_stream(WORK / "mp4" / f"{variant['id']}.mp4")
        if not _pix_fmt_ok(variant, stream.get("pix_fmt", "")) or stream.get("color_range") != variant["range"] or stream.get("color_space") != "bt709":
            die(f"{variant['id']}: encoded color metadata is not what the command asked for.", json.dumps(stream))
        commands[variant["id"]] = {
            "encode": record["encode"],
            "decode": record["decode"],
            "pix_fmt": variant["pix_fmt"],
            "range": variant["range"],
            "crf": variant["crf"],
            "preset": variant["preset"],
            "x264_params": variant["x264_params"],
            "profile": variant["profile"],
            "input": variant["source"],
            "probed": stream,
        }
        frame_counts[variant["id"]] = record["frame_count"]
    (RESULTS / "commands.json").write_text(json.dumps(jsonable(commands), indent=2) + "\n", encoding="utf-8")
    (RESULTS / "frame_counts.json").write_text(json.dumps(frame_counts, indent=2) + "\n", encoding="utf-8")
    print("decoded frame counts: " + ", ".join(f"{key}={value}" for key, value in frame_counts.items()))


if __name__ == "__main__":
    main()
