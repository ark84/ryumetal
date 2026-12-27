# RyuMetal

A macOS media player built around a custom Metal rendering pipeline —
madVR-style picture processing for Apple Silicon, mouse-only controls,
tuned for a 120 Hz HDR TV/monitor.

FFmpeg decodes any container/codec (VideoToolbox hardware decode with
zero-copy IOSurface frames, software fallback). Frames go through
MetalFX / VideoToolbox upscaling, frame interpolation, post-processing
and HDR tone mapping, and are presented at up to 120 fps.

![Platform](https://img.shields.io/badge/platform-macOS%2014%2B%20(26%2B%20for%20VT%20features)-black)
![License](https://img.shields.io/badge/license-MIT-blue)

## Features

### Picture
- **Upscaling**: MetalFX Temporal and Spatial scalers, VideoToolbox
  Super Resolution (VT-SR, macOS 26), forced bypass for native 4K.
  Real frames are upscaled once and cached; interpolation warps the
  upscaled pair, so the scaler never re-runs on generated frames.
- **Frame interpolation** ("Smooth"): Off / Blend / Vision optical
  Flow / **VideoToolbox low-latency interpolation on the Neural
  Engine** (macOS 26; 4K sources interpolate at a 1080p canvas and
  upscale) / optional RIFE CoreML model if you supply one.
  VT interpolation runs a pool of 2 sessions (one pair ~55 ms
  exceeds the 41.7 ms pair interval at 24 fps; pool slots are
  reserved before session start and idle wrong-size sessions are
  evicted, so first pairs cannot deadlock the pool). Stats shows
  a plain Gen-frames hit-rate verdict (VT keeping up / behind).
- **Motion blur**: temporal accumulation (Low/Medium/High) at
  half resolution, mix fused into the post pass — helps 24 fps
  anime pans.
- **Post profiles**: Anime (chroma reconstruction, deband, adaptive
  sharpen, sigmoid contrast), Film (light deband + grain), Clean, Off.
- **HDR**: HDR10 / HLG / **Dolby Vision profile 5/8 with RPU dynamic
  metadata** (per-frame trims, reshaping) tone-mapped in a fused
  kernel. **EDR output** (`rgba16Float` + extended linear sRGB) when
  the display reports headroom, so highlights keep their real
  luminance ratio instead of being compressed to SDR white.
- **SDR → HDR expansion** on EDR displays: inverse tone mapping with
  skin/midtone protection and a saturation guard (Mild 1.6× /
  Strong 2.8×, capped by display headroom).
- **Templates**: Anime and 4K HDR presets (scaler, smoothing, post,
  EDR, expansion, blur) auto-loaded by content, re-tunable via
  "Save Current as …". Per-file settings override templates.

### Playback
- Any container/codec FFmpeg reads (MKV, MP4, …), still images too.
- Audio: float32 stereo at native sample rate (up to 192 kHz),
  explicit 5.1/7.1 downmix, AVAudioEngine clock as master.
  Switching output device mid-playback (HDMI/speakers/Bluetooth)
  rebuilds the engine and resyncs at the same position. The "Out"
  button next to the volume slider lists output devices and
  switches RyuMetal's own output only — the system default and
  other apps are untouched. The choice is remembered by device;
  "System Default" in the menu clears it.
  (No Atmos object rendering or bitstream passthrough.)
- Subtitles: embedded text tracks (SRT/ASS/mov_text), Japanese-first
  track selection, delay adjustment, external subtitle files.
- Chapters (menu + seek-bar ticks), seek-bar **scene thumbnails**,
  history, per-file resume (position, volume, speed, tracks, all
  picture settings), auto-play next episode in folder, screenshots.
- Playback stats overlay: grouped sections (FILE / PLAYBACK /
  QUALITY / OUTPUT / AUDIO / PERFORMANCE), one fact per line,
  aligned labels, text wraps — nothing cut off. Per-pass GPU timing.
- Display-sleep prevention while playing; draw rate caps when
  paused/static.

### Controls (mouse only — no keyboard needed)
- Click: pause/resume · Double-click or right-click: fullscreen
- Scroll: volume · Shift+scroll: seek · Middle-click: post profile
- On-screen bar: seek, chapters, history, audio/subtitle/speed menus,
  stats, screenshot, fullscreen. The quality buttons (scaler,
  smoothing, post, HDR/EDR, motion blur, template, graph, governor)
  are hidden by default behind the "Quality ◂" button (anchored
  just before Stats, never moves) — click it and they expand to
  its left; click again to collapse. Right-click the HDR button cycles SDR→HDR
  expansion.
- Red button closes the window but the app stays running in the
  Dock (standard Mac behavior); playback pauses while hidden.
  Clicking the Dock icon brings the window back and resumes
  playing from the same spot if it was playing. From fullscreen
  the red button hides in one step (no windowed flash) and the
  Dock restore comes back windowed. Quit with Cmd-Q
  or Dock → Quit.
- Standard menu bar: RyuMetal (About/Hide/Quit Cmd-Q), File
  (Open Cmd-O, Close Window Cmd-W = same hide as red button),
  Playback (Play/Pause, Full Screen Ctrl-Cmd-F), Window
  (Minimize Cmd-M, Zoom, Bring All to Front).

## Requirements

- Apple Silicon Mac (developed/tested on M4).
- **macOS 14+** for the core player. **macOS 26+** for VideoToolbox
  frame interpolation and VT Super Resolution (Neural Engine);
  on older systems those modes fall back automatically.
- Homebrew FFmpeg libraries:
  ```sh
  brew install ffmpeg
  ```
  The build expects them under `/opt/homebrew` (Apple Silicon prefix).
- A 120 Hz display is recommended; HDR/EDR features need a display
  in HDR mode reporting EDR headroom > 1.

## Build

```sh
git clone https://github.com/ark84/ryumetal.git
cd ryumetal
swift run -c release RyuMetal "/path/to/file.mkv"
```

Or build a double-clickable app bundle (ad-hoc signed, installed to
`~/Desktop/RyuMetal.app`):

```sh
chmod +x make-app.sh && ./make-app.sh
```

Launch with no file to get an open-file dialog, or drag-and-drop a
file onto the window/app.

State (resume positions, templates, history) lives in
`~/.config/ryumetal/state.json` (schema-versioned; a corrupt or
newer-schema file is backed up to `state.json.bak`, not discarded). An optional RIFE model can be placed
at `~/Library/Application Support/RyuMetal/RIFE.mlpackage`.

## Notes / limitations

- Single-file Swift app (~9k lines) — a personal player, not a
  framework. Expect rough edges on untested codecs/containers.
- Dolby Vision is decoded and tone-mapped on the Mac; HDMI output is
  HDR10 PQ / EDR, not a true DV signal to the TV.
- **Output precision, in plain words:** with EDR on, the chain is
  10-bit source → float processing → `rgba16Float` surface → macOS →
  the display's HDMI format (12-bit on the author's LG C3). That is
  already more precise than a "convert to 12-bit" step; the benefit
  is smoother gradients / less banding after tone mapping, scaling
  and interpolation, not extra detail from the source. With EDR off
  the output surface is `bgra8` (8-bit), so a 12-bit HDMI mode only
  pads an 8-bit picture. VideoToolbox-interpolated frames are also
  8-bit (the 10→8 conversion feeding VT is dithered, so sub-8-bit
  gradient detail survives spatially; that conversion is written by
  a Metal kernel (hardware bilinear sampler, dedicated queue)
  straight into the NV12 IOSurface VT reads, each frame converted
  once and reused as the next pair's previous frame, with the CPU
  conversion as fallback); real frames keep their source
  precision. The Stats overlay shows this as a plain-words Precision
  verdict.
- **Quality governor:** degrades one stage at a time (motion blur
  off → post sharpen/deband off → scaler Spatial) only when GPU time
  is over budget *and* presented intervals show real missed vsyncs
  (nominal interval from the interval ring, so VRR cannot hide the
  misses); Stats states the verdict in plain words. VT generated
  phases are Spatial-upscaled once per pair/phase and phase-repeat
  draws reuse the cached upscale without re-converting.
- The app links Homebrew FFmpeg dynamically and is ad-hoc signed;
  it is not notarized. First launch may need right-click → Open.

## License

MIT — see [LICENSE](LICENSE). FFmpeg is licensed separately
(LGPL/GPL depending on build); this project links it dynamically
from your Homebrew installation.
