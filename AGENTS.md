This file is the roadmap AIND-PLN-1204 section 15.1 bootstrap, placed at the repo root for the Phase 0 hand-off. Spike packets say not to edit this file otherwise.

# Rotoscope (working name; Wil picks the name)
## What this is
A personal web app for Wil: pick a phone or laptop clip, tap the subject, a RunPod Serverless GPU tracks it with SAM 2.1, fix any frame, export a green-screen MP4 and a matte MP4 for PowerDirector. The tool only cuts. Output pixels are always the original pixels. Mobile and social quality, not cinema.
## Stack
TypeScript + React (Vite). Hosting: Cloudflare Pages + Pages Functions behind Cloudflare Access. Storage: Cloudflare R2. GPU: one RunPod Serverless endpoint running SAM 2.1 (Apache-2.0) + ffmpeg. Code packets drafted with Claude Duet, QC'd by Grok², built by Grok Build on grok-4.7 only.
## Known risks
- Never send video through a Worker (100 MB body cap). Direct to R2.
- RunPod payloads 10 MB / 20 MB and results expire: the handler writes to R2 and returns small JSON.
- Cold start can be up to about 2 minutes: always show a warm-up message.
- Jobs are stateless: each preview and re-track can pay a cold start.
- No service worker (stale-copy bug).
- Phone: state must survive backgrounding and the file picker; resume by job ID.
- UI is Option C (viewer plus a bottom sheet with tabs). Windows high contrast is ON on the laptop: never show state by fill or color alone.
- The viewer always uses the H.264 or frame-image proxy, not the original clip. One shared function maps taps to source-pixel coordinates (T0/T7 check).
## Rules
- Commercial-use licenses only. No MatAnyone, VideoMaMa or other non-commercial models.
- Cut-only: no generative step, no repaint, no upscale of subject pixels. The pixel-equality check must pass.
- Never rename, overwrite or delete user files. Source clips are read-only.
- Every failure shows a plain sentence and a retry.
- Every GPU job has an executionTimeout and a spend guard; preview builds cannot spend.
- Run log, per-frame metrics, version stamp and Debug sheet are never removed.
- No secrets in code, files, chat or logs.
- Test on a preview link on the real S25 and laptop, in motion and mid-frame, with high contrast ON on the laptop.
- One phase at a time; stop at the gate.
## Roadmap
Phase 0: Spikes SP1–SP11 and debug design (gate: SP1, SP3, SP4, SP5, SP7, SP8, SP10 pass)
Phase 1: Foundation (gate: opens on both devices behind login, stamp matches)
Phase 2: Connections (gate: 10 s clip, one tap, 17-frame preview, run log)
Phase 3: Core editing (gate: Wil cuts two clips; red flags right on T3)
Phase 4: Edges and exports (gate: exports open and key in PowerDirector; cut-only check passes)
Phase 5: Polish (gate: no dead ends)
Phase 6: Launch check (gate: section 13 passes; guide followed cold)
## Current phase
Not started. Waiting on Wil's approval of v2 and his decisions.
