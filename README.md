# RyuMetal

A personal macOS media player with a custom Metal pipeline:
madVR-style picture processing for Apple Silicon, mouse-only
controls, tuned for a 120 Hz HDR TV or monitor.

FFmpeg decodes the file (VideoToolbox hardware decode, zero-copy
IOSurface frames, software fallback). MetalFX / VideoToolbox
upscaling, frame interpolation, post-processing and HDR tone
mapping present at up to 120 fps.

![Platform](https://img.shields.io/badge/platform-macOS%2014%2B%20(26%2B%20for%20VT%20features)-black)
![License](https://img.shields.io/badge/license-MIT-blue)

## Features

### Picture

- **Upscaling** — MetalFX Temporal and Spatial, VideoToolbox Super
  Resolution (VT-SR, macOS 26), bypass for native 4K. Click the
  scaler button for the menu: Temporal / Spatial / VT-SR sharpness
  (Soft 15% default, Medium 25%, Strong 50%, Detail 0, Raw) /
  bicubic smoothing on-off. Real and generated frames always use
  the same sharpness, so it cannot alternate between them.
- **Frame interpolation** — VideoToolbox (macOS 26), RIFE (optional
  model), optical Flow, or exact-alpha Blend. VT phases follow
  presentation steps (pair interval ÷ refresh): one step
  (source at/above display rate) requests and computes no VT
  phase at all; two steps (60 fps at 120 Hz) requests only the
  .5 phase, presented directly; more steps blend the exact
  slot alpha from VT quarter phases (.25/.5/.75) and the real
  endpoints (24/25 fps at ~120 Hz: .2/.4/.6/.8; 30 fps: the
  quarters exactly). Canvas-first rate classes — pair interval
  under 25 ms (50/60 fps) and quarter-phase pairs under 37 ms
  (30 fps class) — try a canvas/content NV12 VT input before
  native size, so the Neural Engine input fits the pair
  interval: 1280×720 (a 1536×864 canvas for 4K 30 fps was
  tried: hit fell from 100% to 73% and the flicker was
  unchanged, so canvas size was not the cause and 720p
  stays). Exact phases
  are kept, the trade is input size (labelled in the Log,
  full attempt chain remains as fallback). Downscaled VT
  inputs are area-averaged over the source footprint, not
  single-tap bilinear (which aliases at 3x). 24/25 fps stay native-first. Generated slots
  are a Spatial upscale to output size plus detail
  transferred from the real pair in the post pass, on every
  SDR path — including native-4K bypass, where the real
  frames are native and a downscaled-canvas generated slot
  would otherwise alternate soft against them (strength
  scales with how much resolution the VT canvas dropped,
  up to 60% for a 720p canvas against 4K real frames; a
  native-size generated frame needs none). Generated VT
  frames are also stabilised toward the exact-alpha Blend
  of the real pair plus a diff-gated temporal EMA
  (Stab 50% default; motion trusts VT) on every SDR path,
  root and native-4K bypass alike — on the bypass path the
  real pair is downscaled to the generated frame's size
  for this, cached per frame. HDR generated slots are
  exempt from detail transfer and stabilisation (labelled
  in the Log with applied/fallback/exempt counters).
- **Post** — Anime / Film / Off profiles: sharpen, deband, chroma
  reconstruction, grain (Film). Motion blur mixes the previous
  frame at half resolution. With Smooth Off, repeated draws of
  the same source frame blit a cached final frame instead of
  re-running tone-map + post at display rate; Film grain gets a
  new pattern per source frame, not per vsync.
- **HDR** — PQ/HLG tone mapping to an EDR `rgba16Float` surface
  when the display reports headroom. Endpoint tone-maps are
  cached by identity (VT phase, real cur/next carry, alpha
  0/1, Blend/VT-miss, Smooth Off repeats): the same frame under
  the same settings is not tone-mapped twice. On the HDR/old
  scaler path, Spatial/Temporal output (including the VT-SR
  preference's Temporal fallback — VT-SR is SDR-only, labelled
  as such in Stats) is cached by presented identity, so repeat
  draws encode no scaler pass and Temporal history is never
  fed duplicates. Dolby Vision Profile 8 RPU
  trims (L8/L2) are applied on the Mac; Profile 5 colour is
  labelled unsupported/approximate. Output is HDR10 PQ / EDR over
  HDMI, not a true Dolby Vision signal to the TV.
- **SDR → HDR expansion** on EDR displays (Mild 1.6× / Strong
  2.8×, capped by headroom, skin/midtone protection).
- **Templates** — Anime and 4K HDR presets auto-loaded by content;
  per-file settings override them.

### Playback

- Any container/codec FFmpeg reads, still images too.
- Audio: float32 stereo, explicit 5.1/7.1 downmix, AVAudioEngine
  clock as master. The **Out** button switches RyuMetal's own
  output device only; the system default is untouched. Switching
  output (playing or paused) resyncs at the current position, so
  Play resumes immediately. No Atmos
  object rendering or bitstream passthrough.
- Subtitles: embedded text tracks (SRT/ASS/mov_text) and bitmap
  tracks (PGS/DVD/DVB/XSUB, rendered as an image overlay scaled
  from the subtitle canvas into the letterboxed picture; text is
  preferred when a file offers both), external same-basename
  `.srt`/`.ass` sidecars auto-loaded, delay adjust. No
  forced-only filtering: a bitmap track shows every cue it
  carries.
- Chapters, seek-bar scene thumbnails, history, per-file resume
  (position, volume, speed, tracks, picture settings), auto-play
  next episode, screenshots (EDR highlights soft-rolled, not
  clipped).
- **Stats** overlay: plain-words verdicts only — file, playing,
  quality combo, precision, performance OK/dropping + reason.
- **Log** button (Playback → Save Stats Log, Cmd-L): appends a
  full counter snapshot to `~/Desktop/apps/debug-files/ryumetal-log.txt` for
  debugging. Share that file instead of a photo of Stats.

### Controls (mouse only — no keyboard needed)

- Click: pause/resume · Double-click or right-click: fullscreen
- Scroll: volume · Shift+scroll: seek · Middle-click: post profile
- Quality buttons hide behind **Quality ◂** (anchored before
  Stats, expands left). Right-click Stats cycles the VT A/B test
  modes; right-click HDR cycles SDR→HDR expansion.
- Red button hides the window, app stays in the Dock, playback
  pauses; Dock click restores and resumes. Quit with Cmd-Q.
- Menu bar: RyuMetal / File (Open Cmd-O) / Playback (Play/Pause,
  Save Stats Log Cmd-L, Full Screen Ctrl-Cmd-F) / Window.

## Requirements

- Apple Silicon Mac (developed/tested on M4).
- macOS 14+ core; macOS 26+ for VT interpolation and VT-SR
  (older systems fall back automatically).
- Homebrew FFmpeg under `/opt/homebrew`: `brew install ffmpeg`
- 120 Hz display recommended; HDR/EDR needs a display in HDR
  mode reporting EDR headroom > 1.

## Build

```sh
git clone https://github.com/ark84/ryumetal.git
cd ryumetal
swift run -c release RyuMetal "/path/to/file.mkv"
```

Or a double-clickable app bundle (ad-hoc signed, installed to
`~/Desktop/RyuMetal.app`):

```sh
chmod +x make-app.sh && ./make-app.sh
```

Launch with no file for an open dialog, or drag-and-drop.
State lives in `~/.config/ryumetal/state.json` (schema-versioned;
corrupt/newer files are backed up, not discarded). Optional RIFE
model: `~/Library/Application Support/RyuMetal/RIFE.mlpackage`.

## Limitations

- Single-file Swift app (~20k lines), a personal player, not a
  framework. Expect rough edges on untested codecs/containers.
- No true TV-led Dolby Vision (see HDR above).
- Output precision: EDR on = 10-bit source → float processing →
  `rgba16Float` → display HDMI format, smoother gradients than
  any explicit 12-bit step. EDR off = 8-bit surface. VT
  interpolated frames are 8-bit (dithered 10→8 input); real
  frames keep source precision. Stats shows this in plain words.
- **No auto quality degrade.** Settings are always the user's;
  heavy scenes (e.g. Temporal + VT + Blur High at 4K120) can
  exceed an M4's GPU budget and drop fps. Stats says so plainly;
  a lighter scaler or lower Blur is the user's lever. Native
  4K HDR with VT interpolation still runs a full 4K post pass
  per presented slot; that is the remaining cost floor.
- Brief (~1 s) picture settling after seek in Temporal/VT-SR is
  known and accepted.
- Links Homebrew FFmpeg dynamically, ad-hoc signed, not
  notarized. First launch may need right-click → Open.

## License

MIT — see [LICENSE](LICENSE). FFmpeg is licensed separately
(LGPL/GPL depending on build) and linked dynamically from your
Homebrew installation.
