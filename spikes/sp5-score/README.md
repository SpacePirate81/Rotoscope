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

## Open, not settled here

D8 (real versus synthetic footage) is open. Wil decides. This clip is synthetic. Stored versus upright pixel space is open. Wil decides. This clip is generated upright, so that question does not come up for these frames. Whether the two modules stay is open. Wil decides.
