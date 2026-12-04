"""SP3(b) files for Wil. Grok Build does not upload them."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin

from common import HANDOFF, HEIGHT, N_FRAMES, NAVY, RESULTS, WIDTH, WORK, die, frame_name, jsonable, load_png, save_png
from encode import VARIANTS, encode_command, run_ffmpeg

CONTROL_NAMES = {
    "V1": "AIND-VID-1204_SP3b_green_V1.mp4",
    "V1F": "AIND-VID-1204_SP3b_green_V1F.mp4",
}
MATTE_NAME = "AIND-VID-1204_SP3b_matte_V1.mp4"
NAVY_NAME = "AIND-IMG-1204_SP3b_background.png"
V1 = next(variant for variant in VARIANTS if variant["id"] == "V1")


def _probe(path: Path) -> dict:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "format=duration,size,bit_rate:format_tags=comment:stream=nb_read_frames,width,height,pix_fmt,color_space,color_range,color_primaries,color_transfer,avg_frame_rate,codec_name",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        die(f"ffprobe failed for {path.name}.", exc.stderr or exc.stdout or exc)
    return json.loads(proc.stdout)


def _frame_count(stream: dict) -> int:
    raw = stream.get("nb_read_frames")
    if raw in (None, "N/A", ""):
        return 0
    return int(raw)


def _require_probe(path: Path, frames: int, color_range: str) -> dict:
    probe = _probe(path)
    stream = probe["streams"][0]
    duration = float(probe["format"].get("duration", "0"))
    count = _frame_count(stream)
    if count != frames:
        die(f"{path.name}: FAIL, looped file has {count} frames, expected {frames}.", json.dumps(probe))
    if not (8.5 <= duration <= 9.6):
        die(f"{path.name}: FAIL, duration {duration} s is not about 10 seconds (3 loops).", json.dumps(probe))
    if stream.get("color_space") != "bt709" or stream.get("color_range") != color_range:
        die(
            f"{path.name}: FAIL, color metadata is not bt709 {color_range}.",
            json.dumps(probe),
        )
    actual_pix = stream.get("pix_fmt")
    allowed_pix = ("yuv420p", "yuvj420p") if color_range == "pc" else ("yuv420p",)
    if actual_pix not in allowed_pix:
        die(f"{path.name}: FAIL, pix_fmt is {actual_pix}, expected {allowed_pix}.", json.dumps(probe))
    print(f"{path.name}: {count} frames, {duration:.3f} s, {stream.get('pix_fmt')} {stream.get('color_range')} PASS")
    return probe


def _loop(source: Path, dest: Path, stamp: str) -> None:
    list_path = WORK / "concat" / f"{dest.stem}.txt"
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text("".join(f"file '{source.resolve()}'\n" for _ in range(3)), encoding="utf-8")
    command = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_path),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        "-metadata",
        f"comment=SP3a_{stamp}",
        str(dest),
    ]
    run_ffmpeg(command, f"loop {dest.name}")


def _yuv_frame(mp4: Path, index: int) -> dict:
    raw = WORK / f"{mp4.stem}_frame{index}.yuv"
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(mp4),
        "-vf",
        f"select=eq(n\\,{index})",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        str(raw),
    ]
    run_ffmpeg(command, f"yuv {mp4.name} frame {index}")
    expected = WIDTH * HEIGHT * 3 // 2
    data = np.fromfile(raw, dtype=np.uint8)
    if data.size != expected:
        die(
            f"The raw YUV frame of {mp4.name} is the wrong size.",
            f"bytes={data.size} expected={expected}",
        )
    y_size = WIDTH * HEIGHT
    chroma = (WIDTH // 2) * (HEIGHT // 2)
    y_plane = data[:y_size]
    u_plane = data[y_size:y_size + chroma]
    v_plane = data[y_size + chroma:]
    values, counts = np.unique(y_plane, return_counts=True)
    histogram = [{"value": int(value), "count": int(count)} for value, count in zip(values, counts)]
    total = int(y_plane.size)
    at_16 = int(np.sum(y_plane == 16))
    at_235 = int(np.sum(y_plane == 235))
    return {
        "frame": index,
        "y_histogram": histogram,
        "y_min": int(y_plane.min()),
        "y_max": int(y_plane.max()),
        "pct_y_16": 100.0 * at_16 / total,
        "pct_y_235": 100.0 * at_235 / total,
        "pct_y_other": 100.0 * (total - at_16 - at_235) / total,
        "u_min": int(u_plane.min()),
        "u_max": int(u_plane.max()),
        "v_min": int(v_plane.min()),
        "v_max": int(v_plane.max()),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    stamp_path = RESULTS / "stamp.json"
    chosen_path = RESULTS / "chosen.txt"
    if not stamp_path.is_file() or not chosen_path.is_file():
        die("The stamp or the chosen variant is missing, so the SP3(b) files were not made.", f"{stamp_path} {chosen_path}")
    stamp_payload = json.loads(stamp_path.read_text(encoding="utf-8"))
    stamp = f"{stamp_payload['git']}_{stamp_payload['time']}"
    chosen = chosen_path.read_text(encoding="utf-8").strip()
    HANDOFF.mkdir(parents=True, exist_ok=True)

    made = []
    probes = {}
    for variant_id, filename in CONTROL_NAMES.items():
        source = WORK / "mp4" / f"{variant_id}.mp4"
        dest = HANDOFF / filename
        _loop(source, dest, stamp)
        probes[filename] = _require_probe(dest, N_FRAMES * 3, "tv")
        made.append(filename)

    if chosen not in CONTROL_NAMES and chosen != "V1":
        extra_name = f"AIND-VID-1204_SP3b_green_{chosen}.mp4"
        source = WORK / "mp4" / f"{chosen}.mp4"
        if not source.is_file():
            die(f"The recommended variant {chosen} has no MP4 to loop.", str(source))
        dest = HANDOFF / extra_name
        _loop(source, dest, stamp)
        variant = next(item for item in VARIANTS if item["id"] == chosen)
        probes[extra_name] = _require_probe(dest, N_FRAMES * 3, variant["range"])
        made.append(extra_name)

    matte_dir = WORK / "matte_frames"
    matte_dir.mkdir(parents=True, exist_ok=True)
    for index in range(N_FRAMES):
        mask = load_png(WORK / "mask_hard" / frame_name(index))
        gray = np.stack([mask, mask, mask], axis=-1)
        save_png(matte_dir / frame_name(index), gray)
    matte_master = WORK / "mp4" / "matte_V1.mp4"
    command = encode_command(str(matte_dir / "%05d.png"), str(matte_master), V1, stamp)
    run_ffmpeg(command, "matte V1 encode")
    matte_dest = HANDOFF / MATTE_NAME
    _loop(matte_master, matte_dest, stamp)
    probes[MATTE_NAME] = _require_probe(matte_dest, N_FRAMES * 3, "tv")
    made.append(MATTE_NAME)
    yuv = _yuv_frame(matte_master, 45)

    navy_path = HANDOFF / NAVY_NAME
    navy = Image.new("RGB", (WIDTH, HEIGHT), NAVY)
    info = PngImagePlugin.PngInfo()
    info.add_text("stamp", f"SP3a_{stamp}")
    info.add_text("description", "plain navy plate RGB (0, 0, 128) for the SP3(b) key check")
    navy.save(navy_path, pnginfo=info)
    made.append(NAVY_NAME)

    note = f"""SP3(b) handoff files. Grok Build does not upload these. Grok² uploads them to Wil's Drive.

Control-number files:
- {CONTROL_NAMES['V1']}: V1 green composite, 90 frames looped 3 times (about 9.009 seconds).
- {CONTROL_NAMES['V1F']}: the same with the feathered mask.
- {MATTE_NAME}: hard mask as black and white, encoded with V1 settings (yuv420p, tv, CRF 18, preset medium, bt709).
- {NAVY_NAME}: 1920×1080 plain navy, RGB (0, 0, 128).

The loop is a bitstream copy of the measured encode, repeated 3 times, with +faststart so a phone can start playback. Faststart does not change the pictures.

Matte luma on frame 45 of the 90-frame master (the encoder's Y plane, tv range). The packet asks for values only 16 and 235, or a record of what the encoder actually wrote:
- Y min {yuv['y_min']}, Y max {yuv['y_max']}
- percent of Y samples at 16: {yuv['pct_y_16']:.4f}
- percent of Y samples at 235: {yuv['pct_y_235']:.4f}
- percent of Y samples at any other value: {yuv['pct_y_other']:.4f}
- U range {yuv['u_min']} to {yuv['u_max']}, V range {yuv['v_min']} to {yuv['v_max']}

Other Y values are expected on edges because the packet's scale filter uses ffmpeg's default scaler, which softens the step before x264. Flat regions are the 16 and 235 samples.

Stamp: SP3a_{stamp}
These synthetic files do not close roadmap done-checklist item 25 or the Phase 4 PowerDirector gate.
Wil's phone and laptop check is still required. Verdicts are words.
"""
    (HANDOFF / "README.txt").write_text(note, encoding="utf-8")
    files = {}
    for filename in made:
        path = HANDOFF / filename
        files[filename] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    payload = {
        "files": files,
        "probes": probes,
        "matte_yuv_frame45": yuv,
        "matte_encode_command": command,
        "navy_rgb": list(NAVY),
        "loops": 3,
        "stamp": stamp,
    }
    (RESULTS / "handoff.json").write_text(json.dumps(jsonable(payload), indent=2) + "\n", encoding="utf-8")
    print("SP3(b) files: " + ", ".join(made))


if __name__ == "__main__":
    main()
