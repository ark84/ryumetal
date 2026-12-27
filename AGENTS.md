# AGENTS.md — working on RyuMetal with an AI

RyuMetal is a personal macOS media player (M4 Mac mini + LG C3 OLED),
directed by its owner Ryu, who has almost no coding knowledge and
judges everything by eye test and trade-off. Code is written with AI.
This file is for any AI (or human) picking the project up.

## Shape of the code

- Single file by design: `Sources/RyuMetal/main.swift` (~11k lines).
  Do not split it into modules unless Ryu asks. Search is the map.
- Swift + FFmpeg (Homebrew) + Metal/VideoToolbox. Build:
  `./make-app.sh` produces `~/Desktop/RyuMetal.app`.
  `swift build -c release` alone is the compile check (~15s warm,
  ~200s cold — a slow first build after restart is normal).
- Top-level `let`s in main.swift are NOT in scope inside types
  declared there. AppDelegate holds weak refs set at creation;
  follow that pattern instead of referencing globals.

## Rules that came from real failures

- **The eye beats the stats.** "0 dropped frames" once hid visible
  stutter. Never claim motion/picture quality from counters alone;
  Ryu's watching is the verdict.
- **Root fix over workaround.** If a workaround is shipped, label
  it as one in code and README. Ryu rejects silent workarounds.
- **Plain-words UI.** Every label/readout must explain itself at
  the moment of use (verdict + action), because the owner will
  forget what raw format names mean. Stats lines are sectioned,
  short lines grouped, long lines split, never clipped.
- **Standard Mac behavior.** Red button hides window + pauses,
  app stays in Dock, Dock click restores + resumes, Cmd-Q quits.
  Fullscreen red hides in one step. Standard menu bar exists.
  Do not reintroduce quit-on-close or window-revival hacks;
  the window never actually closes (orderOut), because reviving
  a closed MTKView froze the picture twice.
- **Mouse-only.** Owner has no physical keyboard at the Mac.
  Every action needs a clickable control; shortcuts are extras.
- **Quality buttons collapse.** The Quality toggle is anchored
  before Stats and expands left; group hidden by default.

## Playback facts not to re-derive

- No true TV-led Dolby Vision from macOS (no public API to
  tunnel RPU metadata bit-perfect through WindowServer).
  RyuMetal does player-led style processing: parses RPU
  (L8 trims preferred, L2 fallback), tone-maps in float,
  outputs EDR. Do not promise "true DV" to the TV.
- VT frame interpolation only offers 8-bit 420v on macOS 26;
  the 10→8 conversion is dithered on purpose. Generated frames
  are upscaled; detail-residual and static-tile skipping were
  built, measured, and removed (invisible / 0% skipped) —
  do not retry without new evidence.
- Motion blur accumulation is half-res; quarter-res was visibly
  worse on anime. Half-res is the floor.
- Governor degrades only on real missed vsync (nominal interval
  from p10 of presented intervals), never on GPU ms alone.
- Stats must include hit-rate/applied counters for any feature
  that can silently not run; averages hid a dead VT path once.

## Process

- One change per build/test cycle; state success/failure before
  the test. Two failed hypotheses → stop and rethink, no third
  variant of the same mechanism.
- Compile-check before asking Ryu to test; if uncompiled, say so.
- Update README in the same change as behavior. Honest limits
  stay in README (no Atmos passthrough, MMR reshaping identity,
  etc.).
- Ryu runs the Terminal paste himself each cycle. That is his
  hand on the build, not friction to automate away.
