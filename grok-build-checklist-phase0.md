# Grok Build checklist — Phase 0, $0 no-setup set (SP3a and SP5)

Re-verify every item before reporting a spike done. This file is the checklist named in `grok-build-handoff-phase0.md`. Source: roadmap AIND-PLN-1204 §12 and §13, each packet's own §6/§7 proof rule (DBUG-PRO-1203 §12), and Wil's standing rules.

Packets in this set do not deploy a site, so roadmap §12 item 10 and the preview-link check are "not applicable" until a later packet. The phone and laptop checks below still apply where the packet names them.

## A. Standing rules (every commit, every report)

1. Model is grok-4.7 only. No Opus. No extra verifier agents.
2. Cut-only: output pixels are the source pixels, never generated, repainted, inpainted or upscaled. Matte operations may change only the matte.
3. Commercial licenses only. A new dependency needs Grok² review of its license and purpose before it is added.
4. Test only the files this spike changed.
5. After one failed fix attempt, stop and report. Do not try a second fix. (Wil's rule. The roadmap says two; that conflict is OPEN and is not yours to settle.)
6. No finish dates in code, docs or reports.
7. No secret, key, token or signed link in the repo, logs, chat or files. Wil enters secrets only in dashboards (roadmap §11.6).
8. No Cloudflare, R2, Access, RunPod, account signup or payment-details screen in this set. If any tool or site asks for a card or a paid plan, STOP. Enter nothing. Report to Grok².
9. Do not rename, overwrite or delete Wil's source clips. Synthetic files you make are fine to replace in the spike folder.
10. Every failure prints a plain sentence plus the raw error, and exits non-zero.
11. Do not settle any OPEN decision. If you must mention one, say it is open and who decides.
12. Confirm from the first commit that the run really started, and put the commit hash in the report.

## B. Roadmap §12 QC list (every packet and every pull request)

1. Licenses are commercial-safe; the dependency allowlist is unchanged.
2. No generative or repainting step; the pixel-equality check is present and tested (or marked not applicable, with why).
3. No secret, key or signed link anywhere in code, logs or files.
4. Every failure shows a plain sentence and a retry (or a non-zero exit with the raw error).
5. The run log and metrics fields match roadmap §7 where they apply.
6. Version stamp is present in the outputs (and on a page, when there is a page).
7. No service worker.
8. Source clips are never renamed, overwritten or deleted.
9. A spend guard exists on every GPU job, and preview builds cannot spend. (This set is $0: say "not applicable, $0" in the report.)
10. Tested on a preview link on the real S25 and the laptop, in motion and mid-frame, not only locally, with high contrast ON on the laptop. (This set has no preview link: say "not applicable, no deployed page." Wil's packet-specific phone and laptop checks in section D still apply.)

## C. Packet proof (paste into the report)

### SP3a (spikes/sp3a-green/**)

From the packet's checks before done:

- The pixel-equality summary (all PASS).
- The decoded frame counts per variant.
- results.csv, plus a short table of the headline numbers: background mean distance, d_in = 1 and 2 rim bleed mean and p95 for white, red and near-green, and interior PSNR, per variant.
- The diagnostic images.
- Tool versions (Python, NumPy, Pillow, SciPy, ffmpeg, libx264).
- The recommendation, labeled INFERENCE, and the list of files created.
- Version stamp in the outputs and in the results JSON header (roadmap §7.1: versions, commands, stamp).
- No network after the tools are installed.
- libx264 is GPL. Whether that is commercial-safe here is INFERENCE; record it, do not treat it as settled.
- Disk use may be about 4 GB (ESTIMATE). Say what you actually used.
- File names for the SP3(b) handoff files use control numbers: AIND-VID-1204_SP3b_green_V1.mp4, AIND-VID-1204_SP3b_green_V1F.mp4, AIND-VID-1204_SP3b_matte_V1.mp4, AIND-IMG-1204_SP3b_background.png.
- Hand the four files to Grok² for Drive upload. Grok Build has no Drive access and does not upload them itself.
- These synthetic files do not close done-checklist item 25 or the Phase 4 PowerDirector gate.

### SP5 (spikes/sp5-score/**) — this hand-off covers the box work on S5-SYN only

From the packet's checks before done, for S5-SYN:

- The SAM 2 commit, the checkpoint SHA-256, Python, PyTorch and CPU details.
- The unit test output for score_reader and frame_metrics, pasted.
- reader_changes_nothing.json for S5-SYN, pasted.
- summary.json for S5-SYN, pasted, with PASS or FAIL per gate item that S5-SYN can answer.
- The PNGs for S5-SYN (plots and synthetic-clip images), handed to Grok² as attachments or files. Do not put them on a public page. No Cloudflare account is needed.
- Seconds per frame on the box CPU.
- PROPOSED thresholds (AUC ≥ 0.95 and ±3 frames) stay proposed until Grok² accepts or changes them in the README.
- score_reader.py and frame_metrics.py are a proposal to keep for Phase 2, pending Wil's OK. Do not move them into a main app tree.

Do not start the real T3 run in this hand-off. T3 needs SP10's normalize step, a clip Wil records, and the contact-sheet rule below.

When T3 is later in scope (not this hand-off): real T3 contact sheets (contact_T3.png and any other image that shows T3 frames) stay on the box, or Grok² attaches them to a private message, or they are shown only after SP8's Access gate is live. They never go on SP10's open test page.

## D. Preview-link check and phone gate

- Preview-link check: not applicable for SP3a or SP5 in this set. Neither spike has a login or a deployed page. State that in the report.
- Phone and laptop gate, after Grok² has given Wil the files:
  - SP3a: Wil's SP3(b) plus phone import check, on the S25 and the laptop (PowerDirector, in motion). Wil says clean or not clean in his own words. Laptop check uses Windows high contrast ON where the packet asks for it. Verdicts are words, never colors. The spike is not done until that check is in, or Grok² records that Wil has deferred it.
  - SP5: for this hand-off, Wil (or Grok² with Wil) opens the S5-SYN plots. Words on the plots (hidden, the 0 line, frame numbers) must be readable with high contrast ON. The T3 contact-sheet review waits until T3 is in scope.
- Nothing is "done" until the packet's Wil check is in, or Grok² records that it is deferred.

## E. Roadmap §13 done-checklist (33 items)

This is the Phase 6 / live-app list. Do not mark any of the 33 items passed from this set. SP3a's synthetic PowerDirector files in particular do not close item 25. Keep the list in the repo for later phases.

## F. What not to start

- Do not start SP1, SP2, SP4 (including a paid or account-backed image build), SP6, SP7, SP8, SP9, SP10, SP11.
- SP9 is optional and is not started unless Wil says he wants it, in his own words.
- Do not create a Cloudflare or RunPod resource. Do not spend.
