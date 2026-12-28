# AGENTS.md — working on RyuMetal with an AI

Personal macOS media player, Apple Silicon, high-refresh HDR
displays. AI-assisted, directed by eye test and trade-off.
Current invariants only — history lives in git log.

## Shape

- Single file by design: `Sources/RyuMetal/main.swift`
  (~18k lines). Do not split without maintainer approval.
  Search is the map.
- Swift + Homebrew FFmpeg + Metal/VideoToolbox.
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
  VT phases quarters .25/.5/.75 only — eighth phases killed
  latency. Exact slot alpha blended from [real0,.25,.5,.75,
  real1]; RIFE exact phases.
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
  transferred from the upscaled real pair on top (Temporal
  40% / Spatial 20% / VT-SR Soft 15% default, 25/50 steps).
  Real and gen sharpness/detail strength always equal.
  bgra8 detail neutral is exactly 128/255, never 0.5.
- Bicubic smoothing (default off): same Catmull-Rom soften on
  real and gen, fused 2-pass, zero cost when off. No gen-only
  base or soften — real/gen profile mismatch flickers.
- Motion blur accumulation half-res is the floor;
  quarter-res was visibly worse on anime.
- Removed, do not retry without new evidence: HDR detail
  residual, static-tile skipping, mip-band detail extract,
  eighth-phase VT, quarter-res blur, governor/adaptive.
- Alpha monotonic within a pair, no exemption at 1.0.
- Smooth Off repeat draws blit the final-frame cache in every
  post profile: Film grain is per source frame, never a reason
  to re-run tone-map+post at display rate. Letterbox clear
  writes bars only when post writes the content rect.
- HDR VT endpoint conversions are cached by identity (phase
  shared by adjacent slots, real next carried to next pair);
  key includes generation/size/format/EDR state.

## Cache / GPU invariants

- Never discard an encoded command buffer after cache
  mutation; commit it in queue order or roll back.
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

## Process

- One change per build/test cycle; state success/failure
  before the test. Two failed hypotheses → stop, rethink.
- Compile-check or say plainly it is uncompiled.
- README updated in the same change as behavior; honest
  limits stay. No dated debug diary in README/AGENTS.
- Hobby scale verification: smoke the touched paths, Log
  counters check the rest. Not every case every time.
