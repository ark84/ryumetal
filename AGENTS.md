# AGENTS.md — working on RyuMetal with an AI

Personal macOS media player, Apple Silicon, high-refresh HDR
displays. AI-assisted, directed by eye test and trade-off.
Current invariants only — history lives in git log.

## Shape

- Single file by design: `Sources/RyuMetal/main.swift`
  (~20k lines). Do not split without maintainer approval.
  Search is the map.
- Swift + Homebrew FFmpeg + Metal/VideoToolbox.
  Known-good Homebrew FFmpeg: 9.1 (verified 2026-12-30).
  If playback breaks after a brew upgrade, check this first.
  `./make-app.sh` → `~/Desktop/RyuMetal.app`;
  `swift build -c release` is the compile check
  (~15 s warm, ~200 s cold after restart is normal).
- Top-level `let`s are NOT in scope inside types.
  AppDelegate holds weak refs set at creation; follow that.

## Rules from real failures

- **Eye beats stats.** Never claim picture/motion quality from
  counters alone; watching real content is the verdict.
- **Cause first, root fix, global application.** Fix every
  mode/path sharing the cause, not the single logged case.
  Report scope: covered / same mechanism / deliberately exempt.
  Workarounds are labelled as workarounds, never silent.
- **No auto quality degrade.** No governor, no adaptive scaler.
  Settings are always the user's; heavy scenes drop fps and
  Stats says so plainly. Fix cost, don't mask it.
- **Plain-words UI.** Labels explain themselves at moment of
  use (verdict + action). Stats panel = human verdicts only;
  full counters go to the Log file under AI DETAIL.
- **Standard Mac behavior.** Red button hides + pauses, Dock
  restores + resumes, Cmd-Q quits, fullscreen red hides in one
  step, standard menu bar. Window never actually closes
  (orderOut) — reviving a closed MTKView froze twice.
- **Mouse-first.** Every action clickable; shortcuts are extras.
  Quality toggle anchored before Stats, expands left, hidden
  by default. Scaler button click opens its menu.

## Playback invariants

- No true TV-led Dolby Vision from macOS. Player-led style:
  RPU L8 trims preferred, L2 fallback, float tone map, EDR out.
  Profile 5 colour labelled unsupported/approximate.
- VT interpolation is 8-bit 420v only; 10→8 input dithered
  with a **static seed** (animated seed = NE shimmer).
  VT phases follow presentation steps
  (round(interval/refresh)): 1 step (source ≥ display) request
  and compute **no** phase (no VT job, no Flow fallback, not a
  gen miss); 2 steps (60→120) request only [.5],
  `numberOfInterpolatedFrames` 1, direct convert, no blend;
  >2 steps quarters .25/.5/.75 only — eighth phases killed
  latency — exact slot alpha blended from
  [real0,.25,.5,.75,real1]; RIFE exact phases. Session pool,
  gen-cache, winner-cache and hard-fail identities include
  phase count (winner/hard-fail also rate class).
- Canvas-first rate classes (`vtRateClass`): high<25 ms pair
  interval (50/60 fps) and tight-quarters<37 ms (quarters in a
  30 fps-class 33.3 ms interval, ~20% under proven 24 fps)
  prefer a canvas/content NV12 before native (smaller NE
  input; native ≤720p already small): 1280×720 always,
  exact phases kept, full chain fallback. A 1536×864
  tight-quarters canvas for >2560-wide sources was tried
  and reverted (2026-12-29 iPhone 3840×2160 29.645 fps
  SDR): 720p hit 100% + flicker, detail 60% applied
  fallback 0 + flicker, 1536×864 won but hit fell to 73%
  (process 26.7 ms / 33.3 ms interval, stale 52,
  gap-reset 38) with flicker unchanged — canvas resolution
  exonerated as flicker root, 1536 regressed hit. Do not
  retry a bigger canvas for this flicker without new
  evidence. Winner-cache identity includes canvas boxes. 24/25 fps stay std native-first (25 fps
  40.0 ms ≈ 24 fps evidence; no degrade without data). Log AI
  DETAIL "Gen phase" line: current source fps, display Hz,
  steps, presented alphas, requested phases, rate class,
  pair counts by plan/steps, canvas wins by rate class.
- **Gen slot cache identity**: key change clears ALL
  sibling slots via `adoptGenUpscaledKey`, every build site
  (root/old present/spread). Spread once set new-pair key +
  one slot, stale .5/.75 bases presented every pair.
  `cachedGenUpscaled` parses dims after `|vt|` (genKey
  contains `|p3`); canBuildSlot checks key prefix.
- **Downscale = area-average, never one bilinear tap.**
  GPU VT input, stab endpoints and post native>output
  sample the source footprint (taps=ceil(scale), cap 4);
  CPU VT input vImage-scales. One tap at 3x aliased into
  NE / mismatched real-vs-gen (iPhone 4K30 flicker
  candidate, eye gate pending). Log counters in Gen phase.
- **VT Pool1 serial is default**: one session, FIFO, pairs in
  PTS order. Pool2 concurrent fed stateful sessions out of
  order and flickered at perfect pacing; Pool2 is A/B test
  only (right-click Stats), never default.
- **Ordered stateful sessions**: VT, VT-SR, RIFE, Temporal
  history and all detail/stab EMAs are fed strictly
  PTS-ordered + contiguous, or reset first. Never across a
  gap, scene cut, or backwards jump. Cuts registered once per
  pair in the lookahead chain; all consumers read the registry.
- **Transitions reset centrally** (seek/open/track/scaler/
  Smooth/template): fresh VT/VT-SR sessions, EMAs reseeded,
  caches dropped, gen held to Blend/real and scaler output
  held to Spatial for first 24 frames while history warms.
  ~1 s seek settling flicker is accepted; do not present
  settling output earlier.
- Generated slots: output-sized Spatial base cached per
  slot/pair, post samples 1:1 like real frames, detail
  transferred from the real pair on top in post. Root path:
  upscaled pair, Temporal 40% / Spatial 20% / VT-SR Soft
  15% default (25/50 steps). Old/bypass SDR path (native
  bypass, >2560, root-unavailable, cached/prebuilt slot):
  presented-size pair at present time, strength
  min(60%, 90% x missing linear resolution gen-vs-real),
  native gen = 0/no transfer; slot/repeat/final-frame cache
  keys carry the strength segment, root slots never hit the
  old cache. HDR gen detail exempt (residual removed:
  invisible/expensive), labelled + counted in Log like
  applied/fallback. Real and gen sharpness/detail strength
  always equal. bgra8 detail neutral is exactly 128/255,
  never 0.5.
- VT gen stabilise (Stab50 default, diff-gated Blend-base
  pull + EMA, motion trusts VT) runs on EVERY SDR VT gen
  path, root and old/bypass alike — never root-only (the
  old path had applied 0 / no VT-match on the 4K30 flicker
  case while root had Stab50). Old/bypass endpoints: real
  cur/next bilinear-downscaled to gen dims, cached per PTS
  with next->cur carry, planar conversion shared with the
  detail pair (same hdrOut/hdrNext slots + PTS bookkeeping,
  no double convert); endpoints also serve as the
  exact-alpha blend's real ends. Fused blend+stab where a
  blend exists, fallback stabilise pass for exact
  quarters/single .5. History advances once per slot build:
  cached slots skip, repeat rebuilds hit the pair+alpha
  identity gate (repeat-skip counted), never a second EMA
  advance or a reset. Stab0 = pure VT baseline, no
  endpoints built. HDR exempt, labelled. Slot/upscale/
  old-scaler/final-frame cache keys carry the stab label.
  Log: applied/EMA/reset/fallback + old/bypass applied/
  fallback + repeat-skip + endpoint encode/hit.
- Bicubic smoothing (default off): same Catmull-Rom soften on
  real and gen, fused 2-pass, zero cost when off. No gen-only
  base or soften — real/gen profile mismatch flickers.
- Motion blur accumulation half-res is the floor;
  quarter-res was visibly worse on anime.
- Removed, do not retry without new evidence: HDR detail
  residual, static-tile skipping, mip-band detail extract,
  eighth-phase VT, quarter-res blur, governor/adaptive.
- Alpha monotonic within a pair, no exemption at 1.0.
- Bitmap subtitles (PGS/DVD/DVB/XSUB) render as a canvas-scaled
  image overlay; text preferred in auto-select, bitmap wins on
  screen if both active, empty/transparent display set = clear.
- Smooth Off repeat draws blit the final-frame cache in every
  post profile: Film grain is per source frame, never a reason
  to re-run tone-map+post at display rate. Letterbox clear
  writes bars only when post writes the content rect.
- HDR endpoint tone-maps are cached by identity on every
  old/HDR path: VT phase (shared by adjacent slots, or the
  single .5), real cur/next carry, alpha 0/1 (alpha 1 does not
  tone-map cur), Blend/VT-miss, Smooth Off repeat, RGBA16
  real-frame identities; key includes PTS/phase, generation,
  seek, size, format, EDR state/headroom. Hit/miss/bypass in
  Log. Fused bypass tone-map+post is exempt (final-frame
  cache covers its Smooth Off repeats when Blur is off).
- Old/HDR-path scaler repeat cache: Spatial/Temporal/VT-SR-
  fallback output cached by presented identity (pair+alpha
  slot or Smooth Off PTS + settings/size/format/generation/
  seek); repeat draws encode nothing, Temporal history fed
  once per identity. Dedicated texture, never `midTexture`;
  paused/static bypass for accumulation refinement; warmup
  Spatial hold baked into the cached slot. VT-SR preference
  on HDR is labelled Temporal fallback (VT-SR is SDR-only).

## Cache / GPU invariants

- Never discard an encoded command buffer after cache
  mutation; commit it in queue order or roll back.
- No property `inout` may span a call that reads Renderer
  texture properties (Swift exclusivity abort: HDR endpoint
  cache protected list vs `&interpTexture`/`&genHDRTextureA/B`
  scratch, P5 crash 2026-12-28). Return textures, assign after.
- Upcoming/slot caches validated by generation + settings
  identity on adoption. Final-frame cache key includes every
  A/B toggle. Template settings are not per-file settings.
- Spread (off-present precompute): at most one buffer in
  flight, slot and upcoming never combined, mandatory =
  next-present deadline only, oversize early work waits.
  Spread ms counted back into GPU busy — never hide work.
- Encoder counter sampling needs dispatch-boundary support;
  Apple silicon is stage-boundary only. Never gate
  `sampleCounters` on `atStageBoundary` (Metal abort).
  On M4 the shared-buffer total is the honest number.
- Any feature that can silently not run needs hit/applied
  counters in Log. Averages hide dead paths. Stage EMAs decay
  on draws where the stage did not run — a stale blur/post
  number from an earlier combo is a reporting bug. Spread
  admission is counted only when spread work exists.
- EOF waits for seek/track/stop, never spins; clock capped
  at EOF.
- Audio graph rebuild (Out switch, external device change,
  failed-switch restore) always invalidates the audio clock
  and resync-seeks to the resume position, paused included:
  node stop drops scheduled buffers + resets sampleTime while
  decode stays lookahead-ahead, so paused-no-seek froze video
  for seconds on Play. Ended exempt. Pre-target audio never
  schedules during preroll, even if Play lands mid-preroll.

## Process

- One change per build/test cycle; state success/failure
  before the test. Two failed hypotheses → stop, rethink.
- Compile-check or say plainly it is uncompiled.
- README updated in the same change as behavior; honest
  limits stay. No dated debug diary in README/AGENTS.
- Hobby scale verification: smoke the touched paths, Log
  counters check the rest. Not every case every time.
