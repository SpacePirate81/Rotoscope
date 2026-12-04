SP3(b) handoff files. Grok Build does not upload these. Grok² uploads them to Wil's Drive.

Control-number files:
- AIND-VID-1204_SP3b_green_V1.mp4: V1 green composite, 90 frames looped 3 times (about 9.009 seconds).
- AIND-VID-1204_SP3b_green_V1F.mp4: the same with the feathered mask.
- AIND-VID-1204_SP3b_matte_V1.mp4: hard mask as black and white, encoded with V1 settings (yuv420p, tv, CRF 18, preset medium, bt709).
- AIND-IMG-1204_SP3b_background.png: 1920×1080 plain navy, RGB (0, 0, 128).

The loop is a bitstream copy of the measured encode, repeated 3 times, with +faststart so a phone can start playback. Faststart does not change the pictures.

Matte luma on frame 45 of the 90-frame master (the encoder's Y plane, tv range). The packet asks for values only 16 and 235, or a record of what the encoder actually wrote:
- Y min 1, Y max 245
- percent of Y samples at 16: 89.8938
- percent of Y samples at 235: 9.7830
- percent of Y samples at any other value: 0.3232
- U range 128 to 128, V range 128 to 128

Other Y values are expected on edges because the packet's scale filter uses ffmpeg's default scaler, which softens the step before x264. Flat regions are the 16 and 235 samples.

Stamp: SP3a_6a4f23c_2026-12-04T20:46:26Z
These synthetic files do not close roadmap done-checklist item 25 or the Phase 4 PowerDirector gate.
Wil's phone and laptop check is still required. Verdicts are words.
