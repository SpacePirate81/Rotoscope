# SP5 — reading the object score (S5-SYN only)

Throwaway spike. `score_reader.py` and `frame_metrics.py`, and their tests, are a proposal to keep for Phase 2, pending Wil's OK. They stay in this folder.

This hand-off runs the synthetic clip only. T3 was not started. T3 needs SP10's normalize step and a clip Wil records.

## What is pinned

- SAM 2 commit `2b90b9f5ceec907a1c18123530e92e794ad901a4` (facebookresearch/sam2, the HEAD that was current on Dec 4, 2026).
- Checkpoint `sam2.1_hiera_tiny.pt` from `https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt`.
- SHA-256 `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`.
- Config `configs/sam2.1/sam2.1_hiera_t.yaml`.
- Device CPU, model weights float32, no autocast. Hole filling is off because the CUDA extension is not built (`SAM2_BUILD_CUDA=0`). The install notes say that post-step is skipped without the extension.

## Licenses

SAM 2.1 code and the Tiny checkpoint are Apache-2.0. No other model. The install also brings PyTorch and torchvision (BSD), NumPy (BSD), Pillow (HPND), hydra-core (MIT), omegaconf (BSD), iopath (MIT), and tqdm (MIT / MPL for the bar). Those are SAM 2's own install requirements.

## PROPOSED numbers

AUC at least 0.95, and the score crossing 0 within 3 frames of each full hide, are PROPOSED. Grok² has not accepted or changed them. They are not a decision.

## Run

From this folder, with the virtualenv already installed and the checkpoint already on disk (the run itself does not download and does not call the network):

```
.venv/bin/python -m unittest test_score_reader.py test_frame_metrics.py test_synthetic.py -v
.venv/bin/python run_sp5.py
```

Outputs land in `out/S5-SYN/` as the packet asks. The repo gitignore ignores a directory named `out`, so the proof files are copied to `results/` as well.

## This run

Code commit `8cfa6fe`. Stamp `SP5_8cfa6fe_2026-12-04T21:06:13Z`.

S5-SYN gates that this run can answer: read every frame PASS, reader changes nothing PASS (0 differing pixels, max logit difference 0), AUC 1.0000 against the PROPOSED 0.95, both hides cross 0 on the first hidden frame and come back on the first partial frame (lags 0 and -5, then 0 and -4) against the PROPOSED 3 frames, control track stays above 0. Wil's T3 check was not run.

Mean time on this CPU is 2.36 seconds per frame. The box reports `Intel(R) Xeon(R) Processor`, 4 cores, x86_64. Python 3.12.3, PyTorch 2.15.0+cpu, NumPy 2.5.4, Pillow 13.0.0.

INFERENCE: every fully hidden frame has an empty mask, so edge certainty is null there and was not compared. area_change separates the two frames that collapse to empty (AUC 1 on those frames only). iou_prev of two empty masks is 1, so the hidden interval looks high-IoU after the first empty frame (AUC 0.17). That is the measurement, not a decision.

The plot and the contact sheet are `results/plot_S5-SYN.png` and `results/contact_S5-SYN.png`. They are also handed over as files. They are not on a page.

## Open, not settled here

D8 (real versus synthetic footage) is open. Wil decides. This clip is synthetic. Stored versus upright pixel space is open. Wil decides. This clip is generated upright, so that question does not come up for these frames. Whether the two modules stay is open. Wil decides.
