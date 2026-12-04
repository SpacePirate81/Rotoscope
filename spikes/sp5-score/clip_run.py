"""One SAM 2.1 Tiny CPU pass over S5-SYN.

use_reader=True reads object_score_logits after each yielded frame.
use_reader=False does not import score_reader. It repeats the pass and compares.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from errors import die

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out" / "S5-SYN"
FRAMES = OUT / "frames"
CHECKPOINT = ROOT / "checkpoints" / "sam2.1_hiera_tiny.pt"
EXPECTED_SHA256 = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
N_FRAMES = 240


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()
    except Exception as exc:
        die("The spike's git hash could not be read.", exc)
        return ""


def _cpu_name() -> str:
    name = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return name or "unknown"


def _load_points() -> dict:
    path = OUT / "points_S5-SYN.json"
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        die(f"The points file {path} could not be read.", exc)
        return {}


def _masks_from_yield(video_masks):
    array = video_masks.detach().float().cpu().numpy()
    if array.ndim == 4 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 3:
        die(
            "SAM returned mask logits in an unexpected shape.",
            f"shape {tuple(video_masks.shape)}",
        )
    return array


def _obj_ids(obj_ids) -> list[int]:
    if hasattr(obj_ids, "tolist"):
        values = obj_ids.tolist()
    else:
        values = list(obj_ids)
    return [int(value) for value in values]


def build_predictor():
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    if not CHECKPOINT.is_file():
        die(
            "The SAM 2.1 Tiny checkpoint is not on disk. The run does not download it.",
            str(CHECKPOINT),
        )
    digest = _sha256(CHECKPOINT)
    if digest != EXPECTED_SHA256:
        die(
            "The checkpoint SHA-256 does not match the file downloaded before the run.",
            f"got {digest} expected {EXPECTED_SHA256}",
        )
    torch.manual_seed(0)
    torch.set_num_threads(4)
    try:
        predictor = build_sam2_video_predictor(
            CONFIG,
            str(CHECKPOINT),
            device="cpu",
            apply_postprocessing=False,
            hydra_overrides_extra=[
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
                "++model.binarize_mask_from_pts_for_mem_enc=true",
                "++model.fill_hole_area=0",
            ],
        )
    except Exception as exc:
        die("The SAM 2.1 Tiny predictor could not be built.", exc)
    dtype = next(predictor.parameters()).dtype
    if dtype != torch.float32:
        die("The predictor is not float32.", str(dtype))
    return predictor, digest, dtype


def _init(predictor):
    try:
        state = predictor.init_state(
            str(FRAMES),
            offload_video_to_cpu=True,
            async_loading_frames=False,
        )
    except Exception as exc:
        die("SAM could not open the S5-SYN JPEG folder.", exc)
    if int(state["num_frames"]) != N_FRAMES:
        die(
            "SAM did not see 240 frames.",
            f"num_frames {state['num_frames']}",
        )
    points = _load_points()
    used = []
    for track in ("1", "2"):
        spec = points["tracks"][track]
        coords = np.asarray(spec["points"], dtype=np.float32)
        labels = np.asarray(spec["labels"], dtype=np.int32)
        try:
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=int(track),
                points=coords,
                labels=labels,
            )
        except Exception as exc:
            die(f"SAM rejected the points for track {track}.", exc)
        used.append({"obj_id": int(track), "points": spec["points"], "labels": spec["labels"]})
    return state, used


def run(use_reader: bool) -> None:
    import sys

    import torch

    if use_reader:
        from score_reader import check_state_layout, read_frame_scores
    elif "score_reader" in sys.modules:
        die(
            "The twin run imported score_reader. It must not.",
            "score_reader is in sys.modules",
        )

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    git_short = _git_short()
    predictor, digest, dtype = build_predictor()
    print(
        f"{'reader' if use_reader else 'twin'} predictor dtype {dtype} checkpoint {digest[:12]}",
        flush=True,
    )
    state, used_points = _init(predictor)
    images = state["images"]
    print(
        f"loaded frames tensor {tuple(images.shape)} bytes {images.numel() * images.element_size()}",
        flush=True,
    )
    if use_reader:
        try:
            check_state_layout(state)
        except Exception as exc:
            die("The SAM state layout check failed.", exc)

    mask_root = OUT / ("masks" if use_reader else "masks_twin")
    logit_root = OUT / "logits"
    for track in ("1", "2"):
        (mask_root / track).mkdir(parents=True, exist_ok=True)
        if use_reader:
            (logit_root / track).mkdir(parents=True, exist_ok=True)

    truth = json.loads((OUT / "truth_S5-SYN.json").read_text())
    labels = {track: truth["tracks"][track]["labels"] for track in ("1", "2")}
    from frame_metrics import frame_metrics

    metrics = []
    timings = []
    prev_mask = {"1": None, "2": None}
    differing_pixels = 0
    png_differing_pixels = 0
    max_logit_difference = 0.0
    frames_seen = 0
    printed_keys = False
    mark = time.perf_counter()
    try:
        with torch.inference_mode():
            stream = predictor.propagate_in_video(state)
            for frame_idx, obj_ids, video_masks in stream:
                seconds = time.perf_counter() - mark
                frame_idx = int(frame_idx)
                ids = _obj_ids(obj_ids)
                logits = _masks_from_yield(video_masks)
                if logits.shape[0] != len(ids):
                    die(
                        "SAM's mask batch does not match the object ids.",
                        f"frame {frame_idx} masks {logits.shape[0]} ids {ids}",
                    )
                scores = None
                if use_reader:
                    if not printed_keys:
                        _print_stored_keys(state, frame_idx, ids)
                        printed_keys = True
                    try:
                        scores = read_frame_scores(state, frame_idx)
                    except Exception as exc:
                        die("The score reader failed.", exc)
                for slot, obj_id in enumerate(ids):
                    track = str(obj_id)
                    logit = np.ascontiguousarray(logits[slot], dtype=np.float32)
                    binary = logit > 0
                    mask_path = mask_root / track / f"{frame_idx:05d}.png"
                    Image.fromarray(binary.astype(np.uint8) * 255, mode="L").save(mask_path)
                    if use_reader:
                        np.save(logit_root / track / f"{frame_idx:05d}.npy", logit)
                        score = None if scores is None else scores.get(obj_id)
                        row = frame_metrics(logit, prev_mask[track], score)
                        row["frame"] = frame_idx
                        row["track"] = obj_id
                        row["label"] = labels[track][frame_idx]
                        row["seconds"] = seconds
                        metrics.append(row)
                    else:
                        saved = np.load(logit_root / track / f"{frame_idx:05d}.npy")
                        if saved.shape != logit.shape:
                            die(
                                "The twin-run logits do not match the reader-run shape.",
                                f"frame {frame_idx} track {track} {saved.shape} vs {logit.shape}",
                            )
                        delta = float(np.max(np.abs(saved.astype(np.float64) - logit.astype(np.float64))))
                        max_logit_difference = max(max_logit_difference, delta)
                        differing_pixels += int(np.count_nonzero((saved > 0) != binary))
                        saved_png = np.array(Image.open(OUT / "masks" / track / f"{frame_idx:05d}.png"))
                        png_differing_pixels += int(np.count_nonzero((saved_png > 0) != binary))
                    prev_mask[track] = binary
                timings.append({"frame": frame_idx, "seconds": seconds})
                frames_seen += 1
                if frames_seen % 10 == 0 or frames_seen == 1:
                    print(
                        f"{'reader' if use_reader else 'twin'} frame {frame_idx} in {seconds:.2f}s",
                        flush=True,
                    )
                mark = time.perf_counter()
    except SystemExit:
        raise
    except Exception as exc:
        die("Propagation failed.", exc)

    if frames_seen != N_FRAMES:
        die("SAM did not yield 240 frames.", f"yielded {frames_seen}")

    if use_reader:
        _write_reader_outputs(
            metrics,
            timings,
            used_points,
            digest,
            str(dtype),
            git_short,
            started,
        )
    else:
        report = {
            "clip": "S5-SYN",
            "differing_pixels": differing_pixels,
            "png_differing_pixels": png_differing_pixels,
            "max_logit_difference": max_logit_difference,
            "frames_compared": frames_seen,
            "tracks_compared": 2,
            "score_reader_imported": "score_reader" in sys.modules,
            "note": "differing_pixels is the binarized logit mismatch against the saved logits. png_differing_pixels is the same comparison against the saved mask PNGs. The twin process does not import score_reader.",
        }
        (OUT / "reader_changes_nothing.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            f"twin differing_pixels {differing_pixels} png_differing_pixels {png_differing_pixels} max_logit_difference {max_logit_difference}",
            flush=True,
        )


def _print_stored_keys(state, frame_idx: int, ids: list[int]) -> None:
    id_map = state["obj_idx_to_id"]
    for obj_idx, obj_id in id_map.items():
        if int(obj_id) not in ids and int(obj_id) not in [int(i) for i in ids]:
            continue
        obj_out = state["output_dict_per_obj"][obj_idx]
        stored = obj_out["cond_frame_outputs"].get(frame_idx)
        bucket = "cond_frame_outputs"
        if stored is None:
            stored = obj_out["non_cond_frame_outputs"].get(frame_idx)
            bucket = "non_cond_frame_outputs"
        if not isinstance(stored, dict):
            print(f"track {obj_id} frame {frame_idx} has no stored output", flush=True)
            continue
        score = stored.get("object_score_logits")
        shape = tuple(score.shape) if score is not None and hasattr(score, "shape") else None
        print(
            f"stored {bucket} track {obj_id} keys {sorted(stored.keys())} score shape {shape}",
            flush=True,
        )


def _write_reader_outputs(metrics, timings, used_points, digest, dtype, git_short, started) -> None:
    (OUT / "metrics.json").write_text(json.dumps({"clip": "S5-SYN", "frames": metrics}, indent=2) + "\n")
    lines = ["frame,track,object_score,label"]
    for row in metrics:
        score = "" if row["object_score"] is None else f"{row['object_score']:.8g}"
        lines.append(f"{row['frame']},{row['track']},{score},{row['label']}")
    (OUT / "scores.csv").write_text("\n".join(lines) + "\n")
    seconds = [row["seconds"] for row in timings]
    tracking = seconds[1:] if len(seconds) > 1 else seconds
    payload = {
        "clip": "S5-SYN",
        "version_stamp": f"SP5_{git_short}_{started}",
        "git_short_hash": git_short,
        "run_time_utc": started,
        "finished_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sam2_commit": SAM2_COMMIT,
        "checkpoint": CHECKPOINT.name,
        "checkpoint_sha256": digest,
        "config": CONFIG,
        "device": "cpu",
        "dtype": dtype,
        "autocast": False,
        "bfloat16_model": False,
        "fill_hole_area": 0,
        "cuda_extension": False,
        "python": platform.python_version(),
        "torch": __import__("torch").__version__,
        "numpy": np.__version__,
        "cpu": _cpu_name(),
        "cpu_count": __import__("os").cpu_count(),
        "points": used_points,
        "frames": N_FRAMES,
        "seconds_per_frame_mean": float(sum(seconds) / len(seconds)),
        "seconds_per_frame_mean_after_first": float(sum(tracking) / len(tracking)),
        "seconds_per_frame_max": float(max(seconds)),
        "seconds_total": float(sum(seconds)),
        "frame_seconds": timings,
        "cost_usd": 0,
        "note": "The first yielded frame includes propagate_in_video_preflight. Hole filling is off because SAM2_BUILD_CUDA=0. SAM still stores its own memory features in bfloat16 inside the predictor; the model weights stay float32 and this run does not use autocast.",
    }
    (OUT / "run_log.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"reader done. mean seconds/frame {payload['seconds_per_frame_mean']:.3f}",
        flush=True,
    )
