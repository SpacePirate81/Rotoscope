"""Run the SP3a spike: source, composite, encode, measure, diagnostics, SP3(b) files."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import PIL
import scipy

from common import RESULTS, ROOT, WORK, die, jsonable
from composite import main as composite_main
from diagnostics import main as diagnostics_main
from encode import main as encode_main
from encode import smoke
from handoff import main as handoff_main
from make_source import main as make_source_main
from measure import main as measure_main


class Tee:
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> None:
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _git(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()
    except subprocess.CalledProcessError as exc:
        die("Could not read git for the version stamp.", exc.stdout or exc)


def _bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for file in path.rglob("*"):
        if file.is_file():
            total += file.stat().st_size
    return total


def _du(path: Path) -> str:
    try:
        proc = subprocess.run(["du", "-sb", str(path)], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        return exc.stderr or ""
    return proc.stdout.strip()


def _versions() -> dict:
    ffmpeg = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True)
    x264 = subprocess.run(["dpkg-query", "-W", "libx264-164"], check=False, capture_output=True, text=True)
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "cpu_count": __import__("os").cpu_count(),
        "ffmpeg_version_text": ffmpeg.stdout,
        "libx264_debian_package": (x264.stdout or x264.stderr).strip(),
        "libx264_note": (
            "ffmpeg -version on this box lists --enable-gpl and --enable-libx264 and does not print a separate "
            "libx264 version line. The Debian package line above is libx264-164. libx264 is GPL. Whether that is "
            "commercial-safe for this use is INFERENCE for Grok² and is not settled."
        ),
    }


def _roadmap_header(stamp: dict, versions: dict) -> dict:
    return {
        "app_version_stamp": f"SP3a_{stamp['git']}_{stamp['time']}",
        "build_time_utc": stamp["time"],
        "model_name": "not applicable, no SAM in SP3a",
        "checkpoint": "not applicable, no SAM in SP3a",
        "sam_version": "not applicable, no SAM in SP3a",
        "python": versions["python"],
        "pytorch": "not applicable, no PyTorch in SP3a",
        "cuda": "not applicable, no GPU",
        "gpu_type": "not applicable, $0, no GPU",
        "settings": {
            "feather_px": 1.5,
            "edge_shrink": "not applied in this spike",
            "smoothing": "not a matte smooth. V3 sets x264 deblock=-2,-2 as an encode setting",
            "plume_track": "not applicable",
            "tracks": "not applicable, synthetic shapes, no SAM tracks",
        },
        "input": {
            "frame_range": "0-89",
            "frame_count": 90,
            "fps": "30000/1001",
            "resolution": "1920x1080",
            "rotation": 0,
            "codec": "png sequence, synthetic",
        },
        "points_per_track": "not applicable, no taps",
        "runpod_endpoint_id": "not applicable, $0, no RunPod",
        "runpod_job_id": "not applicable, $0, no RunPod",
        "runpod_worker_id": "not applicable, $0, no RunPod",
        "job_state_timeline_et": "not applicable, $0, no RunPod",
        "runpod_delay_time": "not applicable, $0, no RunPod",
        "runpod_execution_time": "not applicable, $0, no RunPod",
        "cold_start": "not applicable, $0, no RunPod",
        "estimated_cost_usd": 0,
        "actual_cost_usd": 0,
        "cost_note": "not applicable, $0",
        "verbatim_error": None,
        "secrets": "none",
    }


def _write_final(stamp: dict, versions: dict) -> None:
    commands = json.loads((RESULTS / "commands.json").read_text(encoding="utf-8"))
    measurements = json.loads((RESULTS / "measurements.json").read_text(encoding="utf-8"))
    pixel = json.loads((RESULTS / "pixel_equality.json").read_text(encoding="utf-8"))
    frame_counts = json.loads((RESULTS / "frame_counts.json").read_text(encoding="utf-8"))
    handoff = json.loads((RESULTS / "handoff.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((RESULTS / "diagnostics.json").read_text(encoding="utf-8"))
    recommendation = (RESULTS / "RECOMMENDATION.txt").read_text(encoding="utf-8")
    headline = (RESULTS / "headline.md").read_text(encoding="utf-8")
    disk = {
        "packet_estimate": "about 4 GB (ESTIMATE)",
        "spike_apparent_bytes": _bytes(ROOT),
        "work_apparent_bytes": _bytes(WORK),
        "results_apparent_bytes": _bytes(RESULTS),
        "handoff_apparent_bytes": _bytes(ROOT / "handoff"),
        "du_sb_spike": _du(ROOT),
        "du_sb_work": _du(WORK),
        "note": "Apparent bytes are the sum of file sizes. du -sb is the same count from du. The packet's 4 GB figure is an ESTIMATE of the PNG frames.",
    }
    (RESULTS / "disk.json").write_text(json.dumps(disk, indent=2) + "\n", encoding="utf-8")
    code_files = sorted(path.name for path in ROOT.glob("*.py"))
    code_files += ["README.md", "requirements.txt", ".gitignore"]
    result_files = sorted(str(path.relative_to(ROOT)) for path in RESULTS.rglob("*") if path.is_file())
    handoff_files = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "handoff").rglob("*") if path.is_file())
    work_counts = {}
    if WORK.exists():
        for folder in sorted(path for path in WORK.iterdir() if path.is_dir()):
            files = [item for item in folder.rglob("*") if item.is_file()]
            work_counts[folder.name] = {"files": len(files), "bytes": sum(item.stat().st_size for item in files)}
    files_created = {
        "code": code_files,
        "results": result_files,
        "handoff": handoff_files,
        "work_counts": work_counts,
    }
    (RESULTS / "FILES.txt").write_text(json.dumps(files_created, indent=2) + "\n", encoding="utf-8")
    first = stamp["first_commit"]
    report = {
        "header": {
            "spike": "SP3a",
            "version_stamp": {
                "git_short_hash": stamp["git"],
                "git_full_hash": stamp["full"],
                "time_utc": stamp["time"],
                "text": f"SP3a_{stamp['git']}_{stamp['time']}",
            },
            "first_commit": first,
            "code_commit": {"full": stamp["full"], "short": stamp["git"]},
            "roadmap_7_1": _roadmap_header(stamp, versions),
            "versions": versions,
            "commands": {key: value["encode"] for key, value in commands.items()},
            "decode_commands": {key: value["decode"] for key, value in commands.items()},
            "license_notes": {
                "python_numpy_pillow_scipy": "The packet states these are commercial-safe. No dependency was added beyond that list.",
                "ffmpeg_build": "This box's ffmpeg is configured with --enable-gpl.",
                "libx264": "GPL. Whether that is commercial-safe for this use is INFERENCE for Grok². Not settled.",
            },
            "network_after_install": "The spike scripts do not import a network library and do not open a connection. No download is part of this run.",
            "service_worker": "not applicable, no web page",
            "spend_guard": "not applicable, $0",
            "preview_link": "not applicable, no deployed page",
            "stage_checks": {
                "pixel_equality": pixel["result"],
                "decoded_frame_counts": "PASS" if all(count == 90 for count in frame_counts.values()) else "FAIL",
                "measurements": "PASS",
                "diagnostics": "PASS" if diagnostics["files"] else "FAIL",
                "handoff_files": "PASS" if handoff["files"] else "FAIL",
            },
            "open_items_not_settled": [
                "D8 synthetic versus real source footage is open. Wil decides. This spike is synthetic only.",
                "libx264 commercial safety is INFERENCE for Grok².",
                "PowerDirector support for yuv444p is UNCONFIRMED.",
                "The one-failed-fix rule versus the roadmap's two is open. This hand-off uses Wil's one-fix rule.",
                "The proposed encode and the closeness tolerance are INFERENCE.",
            ],
        },
        "pixel_equality_summary": pixel["summary"],
        "pixel_equality_result": pixel["result"],
        "frame_counts": frame_counts,
        "definitions": measurements["definitions"],
        "variants": measurements["variants"],
        "headline_markdown": headline,
        "recommendation": recommendation,
        "diagnostics": diagnostics,
        "handoff": handoff,
        "disk": disk,
        "files_created": files_created,
    }
    (RESULTS / "results.json").write_text(json.dumps(jsonable(report), indent=2) + "\n", encoding="utf-8")
    print("disk spike bytes", disk["spike_apparent_bytes"])
    print("disk work bytes", disk["work_apparent_bytes"])
    print(disk["du_sb_spike"])
    print(disk["du_sb_work"])


def _copy_artifacts() -> None:
    destination = Path("/opt/cursor/artifacts/sp3a")
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    handoff = ROOT / "handoff"
    for path in handoff.iterdir():
        if path.is_file():
            shutil.copy2(path, destination / path.name)
    diag_dest = destination / "diagnostics"
    diag_dest.mkdir()
    for path in (RESULTS / "diagnostics").glob("*.png"):
        shutil.copy2(path, diag_dest / path.name)
    for name in ("headline.md", "RECOMMENDATION.txt", "results.csv", "results.json", "pixel_equality.txt", "FILES.txt", "run.txt"):
        source = RESULTS / name
        if source.is_file():
            shutil.copy2(source, destination / name)
    note = (
        "SP3a artifacts for Grok². Grok Build does not upload these to Drive.\n"
        "The four control-number SP3(b) files are in this folder.\n"
        "Diagnostic PNGs are in diagnostics/.\n"
        "Wil's PowerDirector and phone check is still required. The spike is not done until that check is in, "
        "or Grok² records that Wil has deferred it.\n"
        "These synthetic files do not close roadmap done-checklist item 25 or the Phase 4 PowerDirector gate.\n"
    )
    (destination / "README.txt").write_text(note, encoding="utf-8")
    print(f"artifacts copied to {destination}")


def run_all() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    full = _git(["rev-parse", "HEAD"])
    short = _git(["rev-parse", "--short", "HEAD"])
    branch_list = _git(["rev-list", "--reverse", "main..HEAD"])
    first_full = branch_list.splitlines()[0] if branch_list else full
    first_short = _git(["rev-parse", "--short", first_full])
    first_subject = _git(["log", "-1", "--format=%s", first_full])
    status = _git(["status", "--porcelain"])
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    stamp = {
        "git": short,
        "full": full,
        "time": now,
        "first_commit": {"full": first_full, "short": first_short, "subject": first_subject},
    }
    (RESULTS / "stamp.json").write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")
    versions = _versions()
    (RESULTS / "versions.json").write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")
    print(f"SP3a run started. code commit {short} {full}")
    print(f"first commit on this branch {first_short} {first_full} {first_subject}")
    print(f"stamp time {now}")
    print("git status at start:")
    print(status or "(clean)")
    print("No network calls are made by this run.")
    smoke()
    make_source_main()
    composite_main()
    encode_main()
    measure_main()
    diagnostics_main()
    handoff_main()
    _write_final(stamp, versions)
    _copy_artifacts()
    print("SP3a run finished.")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "run.txt"
    log_file = log_path.open("w", encoding="utf-8")
    old_stdout = sys.stdout
    sys.stdout = Tee(old_stdout, log_file)
    try:
        run_all()
    except SystemExit as exc:
        print(f"SP3a exited {exc.code}")
        raise
    except Exception as exc:
        die("SP3a stopped because a step raised an unexpected error.", exc)
    finally:
        sys.stdout.flush()
        sys.stdout = old_stdout
        log_file.close()


if __name__ == "__main__":
    main()
