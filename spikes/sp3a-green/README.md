# SP3a — green purity and edge bleed

Throwaway spike. It answers one question: after H.264, how far does a green-screen export drift from the truth. The background distance from (0, 255, 0), the subject's closeness to the source, and the green that bleeds onto the edges.

All of this spike stays in `spikes/sp3a-green/`. It does not touch the app, Cloudflare, R2, RunPod, or any clip of Wil's.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest test_sp3a.py
.venv/bin/python run_sp3a.py
```

The tools are Python, NumPy, Pillow, SciPy (`distance_transform_edt` only), and ffmpeg with libx264. Python, NumPy, Pillow, and SciPy are the packet's commercial-safe set. No other dependency is added.

libx264 is GPL. The ffmpeg on this box is a GPL build (`--enable-gpl`). Whether libx264 is commercial-safe for this use is **INFERENCE** for Grok². It is not settled.

The run does not use the network. Install the tools first, then run.

## What the scene is

Synthetic only. D8 (real footage versus synthetic) is still open. Wil decides. There is no Wil, SpaceX, or NASA footage here.

90 frames, 1920×1080, 30000/1001 fps. A static textured background. Shapes move 3 px per frame, with a small vertical bob. The shapes are a white rectangle (0° edges), a grey diamond (45° edges), an anti-aliased skin-colored circle, filled red, blue, near-green, and dark rectangles, thin lines 1, 2, and 4 px wide, and the small text "SP3a".

The hard mask is 0 or 255. The feathered mask is a Gaussian with sigma 1.5 px, kernel truncated at 4 sigma. Pixels at least 6 px from the edge are snapped back to 0 or 255 so the float tail does not mark the interior as fractional.

Composite: `out = m * source + (1 - m) * (0, 255, 0)`, with `m = mask / 255`, in float64, rounded to uint8. Where the mask is 255, the output pixel is the source pixel. Where the mask is 0, the output pixel is (0, 255, 0). Nothing else touches the subject's pixels.

## Encode

Every encode and decode states bt709 matrix, primaries, and transfer, and the range (`tv` or `pc`). The scale filter is the one in the packet. Its default scaler is left as ffmpeg ships it.

Preset medium is named on V1 and V1F. The other rows do not name a different preset. Medium is set on every variant so the comparison is the CRF, the x264 params, the pixel format, and the range.

V4 (yuv444p) is measured only. PowerDirector support for it is UNCONFIRMED.

V5 asks for yuv420p at full range (`pc`). This box's ffmpeg tags that file `yuvj420p` and sets `color_range` to `pc`. The samples are still 4:2:0, full range. That tag is what the encoder wrote.

## Measurements

Distances use the hard mask for every variant, including V1F.

- Band k means `k - 0.5 <= distance < k + 0.5`.
- Background is outside pixels with `d_out >= 8`.
- Fringe is outside pixels in `d_out` bands 1, 2, 3, and 4.
- Interior is inside pixels with `d_in >= 8`.
- Rim-by-color uses the filled shapes only. The thin lines are reported on their own. The small text is left out of the rim bands so it does not mix with the white rectangle's edge.
- `G_excess = G - (R + B) / 2`. Delta is decoded minus source.
- A thin line's center pixel is "closer to source" only when the distance is strictly less than the distance to pure green.
- V1F is compared with the original source, so its rim numbers include the feather blend and the codec.
- Percentile is NumPy's linear percentile. File size in MB is bytes / 1,000,000.

The recommendation in `results/RECOMMENDATION.txt` is **INFERENCE**. Grok² and Wil accept or change it. The proposed tolerance is for this synthetic clip. It is not a settled guard for the app.

## Outputs

- `results/results.csv` and `results/results.json` (the JSON header follows roadmap §7.1 where those fields apply; RunPod and SAM fields are not applicable, $0)
- `results/pixel_equality.txt`
- `results/headline.md`
- `results/diagnostics/diag_<variant>_<crop>.png` for frame 45
- `handoff/` with the SP3(b) control-number files

The four names Wil downloads:

- `AIND-VID-1204_SP3b_green_V1.mp4`
- `AIND-VID-1204_SP3b_green_V1F.mp4`
- `AIND-VID-1204_SP3b_matte_V1.mp4`
- `AIND-IMG-1204_SP3b_background.png`

Each green and matte file is the 90-frame encode looped 3 times (about 9.009 seconds). The loop is a bitstream copy. `+faststart` is only on that copy so a phone can start playback. It does not change the pictures. The navy plate is RGB (0, 0, 128).

Grok Build does not upload these to Drive. The packet's disk figure of about 4 GB is an **ESTIMATE**. The run writes the measured size in `results/disk.json`.

`work/` holds the PNG frames and is not committed.

## What this does not close

Wil's SP3(b) check, on the S25 and the laptop, in PowerDirector, in motion, is still required. Laptop high contrast is ON where he checks the words. Verdicts are words. The spike is not done until that check is in, or Grok² records that Wil has deferred it.

These synthetic files do not close roadmap done-checklist item 25 or the Phase 4 PowerDirector gate.

There is no service worker and no deployed page. The preview-link check is not applicable. Spend is not applicable, $0.

## This run

Code commit `6a4f23c`. First commit on the branch `307dd6d`. Stamp `SP3a_6a4f23c_2026-12-04T20:46:26Z`.

Pixel-equality summary: PASS (180 frame-checks, 0 failed frames). Decoded frame counts: V1, V1F, V2, V3, V4, and V5 are 90 each.

The headline table is `results/headline.md`. Short version: yuv420p tints the 1 px rim (red d_in=1 95th percentile about 149) and yuv444p does not (about -0.5). CRF and deblock do not move it. The reading is in `results/RECOMMENDATION.txt` and is INFERENCE.

Disk: the packet's about 4 GB is an ESTIMATE. The PNG frames, encodes, and decoded frames in `work/` are 82,677,698 bytes (82.68 MB). The virtualenv is 239,000,671 bytes. `du -sb` of the spike folder is 324,856,245 bytes.

Tools: Python 3.12.3, NumPy 2.5.5, Pillow 13.0.0, SciPy 1.18.1, ffmpeg 6.1.1-3ubuntu5 with `--enable-gpl` and `--enable-libx264`. The Debian package is libx264-164 `2:0.164.3108+git31e19f9-1`. ffmpeg -version does not print a separate libx264 version line.
